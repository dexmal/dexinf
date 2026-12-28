//! Each native replica has one owning execution thread and a bounded queue.
use crate::{
    bundle::Bundle,
    device::DeviceSelector,
    dm1_wire, factory,
    transport::{MultipartAdapter, WorkRequest},
};
use anyhow::Context;
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, FromRequest, Multipart, Request, State},
    http::{StatusCode, header::CONTENT_TYPE},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use dexinf_core::{ActionChunk, Capabilities, InferenceRequest, ModelSession};
use std::{
    collections::HashMap,
    net::SocketAddr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot, watch};

#[path = "server/dm1_body.rs"]
mod dm1_body;
#[path = "server/dm1_flash.rs"]
mod dm1_flash;
#[path = "server/dm1_infer.rs"]
mod dm1_infer;

enum Operation {
    Infer(Vec<WorkRequest>),
    Reset(Option<String>),
    Dm1Flash(dm1_wire::Request),
    Dm1Query(dm1_wire::Request, Instant),
}

#[derive(Debug)]
enum WorkReply {
    Actions(Vec<ActionChunk>),
    Dm1Flash(serde_json::Value),
}

type Reply = oneshot::Receiver<anyhow::Result<WorkReply>>;

struct Work {
    operation: Operation,
    completion: Completion,
}

struct Completion {
    route: Option<RouteUpdate>,
    reply: oneshot::Sender<anyhow::Result<WorkReply>>,
    // Includes execution as well as queueing so an occupied replica counts
    // towards load even as soon as its owner picks up the work.
    permit: OwnedSemaphorePermit,
}

impl Completion {
    fn finish(self, mut result: anyhow::Result<WorkReply>) {
        if let Some(update) = self.route
            && let Err(err) = update.apply(result.is_ok())
        {
            result = Err(err.into());
        }
        drop(self.permit);
        let _ = self.reply.send(result);
    }
}

struct Worker {
    sender: mpsc::Sender<Work>,
    capacity: Arc<Semaphore>,
}

impl Worker {
    fn channel() -> (Self, mpsc::Receiver<Work>) {
        Self::with_capacity(9)
    }

    fn with_capacity(capacity: usize) -> (Self, mpsc::Receiver<Work>) {
        let (sender, receiver) = mpsc::channel();
        (
            Self {
                sender,
                capacity: Arc::new(Semaphore::new(capacity)),
            },
            receiver,
        )
    }

    fn reserve(&self) -> Result<OwnedSemaphorePermit, ApiError> {
        self.capacity.clone().try_acquire_owned().map_err(|_| {
            error(
                StatusCode::SERVICE_UNAVAILABLE,
                "model request queue is full",
            )
        })
    }

    fn submit(
        &self,
        operation: Operation,
        permit: OwnedSemaphorePermit,
        route: Option<RouteUpdate>,
    ) -> Result<Reply, ApiError> {
        let (reply, result) = oneshot::channel();
        self.sender
            .send(Work {
                operation,
                completion: Completion {
                    reply,
                    permit,
                    route,
                },
            })
            .map_err(|_| {
                error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "model execution thread stopped",
                )
            })?;
        Ok(result)
    }
}

struct Affinity {
    index: usize,
    pending: usize,
    last_success: Option<u64>,
}

#[derive(Default)]
struct Routing {
    sessions: HashMap<String, Affinity>,
    sequence: u64,
}

#[derive(Debug)]
struct RoutingUnavailable;

impl std::fmt::Display for RoutingUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("model session routing is unavailable")
    }
}
impl std::error::Error for RoutingUnavailable {}

impl From<RoutingUnavailable> for ApiError {
    fn from(err: RoutingUnavailable) -> Self {
        error(StatusCode::SERVICE_UNAVAILABLE, &err.to_string())
    }
}

fn lock_routing(
    routing: &Mutex<Routing>,
) -> Result<std::sync::MutexGuard<'_, Routing>, RoutingUnavailable> {
    // A poisoned affinity table may disagree with the histories held on GPU workers.
    routing.lock().map_err(|_| RoutingUnavailable)
}

enum RouteEvent {
    Observation(String),
    Reset(Option<String>),
}

impl RouteEvent {
    fn session_id(&self) -> Option<&str> {
        match self {
            Self::Observation(id) => Some(id),
            Self::Reset(id) => id.as_deref(),
        }
    }
}

struct RouteUpdate {
    routing: Arc<Mutex<Routing>>,
    index: usize,
    capacity: usize,
    event: RouteEvent,
}

impl RouteUpdate {
    // Called on the model owner, before replying, so updates retain worker FIFO
    // order even when an HTTP client disconnects. Only successful observations
    // create persistent affinity, mirroring the worker's history LRU.
    fn apply(self, success: bool) -> Result<(), RoutingUnavailable> {
        let mut routing = lock_routing(&self.routing)?;
        match self.event {
            RouteEvent::Observation(id) => {
                routing.sequence += 1;
                let sequence = routing.sequence;
                let entry = routing.sessions.get_mut(&id).unwrap();
                entry.pending -= 1;
                let new_history = success && entry.last_success.is_none();
                if success {
                    entry.last_success = Some(sequence);
                }
                if new_history {
                    let histories = routing
                        .sessions
                        .iter()
                        .filter(|(_, entry)| entry.index == self.index)
                        .filter_map(|(id, entry)| entry.last_success.map(|used| (used, id)));
                    if histories.clone().count() > self.capacity {
                        let oldest = histories.min_by_key(|&(used, _)| used).unwrap().1.clone();
                        routing.sessions.get_mut(&oldest).unwrap().last_success = None;
                    }
                }
            }
            RouteEvent::Reset(Some(id)) => {
                let entry = routing.sessions.get_mut(&id).unwrap();
                entry.pending -= 1;
                if success {
                    entry.last_success = None;
                }
            }
            RouteEvent::Reset(None) if success => {
                for entry in routing
                    .sessions
                    .values_mut()
                    .filter(|entry| entry.index == self.index)
                {
                    entry.last_success = None;
                }
            }
            RouteEvent::Reset(None) => {}
        }
        routing
            .sessions
            .retain(|_, entry| entry.pending > 0 || entry.last_success.is_some());
        Ok(())
    }
}

struct ServiceState {
    workers: Vec<Worker>,
    max_body_bytes: usize,
    routing: Arc<Mutex<Routing>>,
    session_capacity: usize,
    next: AtomicUsize,
    publishing_reset_all: AtomicBool,
    capabilities: Capabilities,
    healthy: Arc<AtomicBool>,
    body_permits: Arc<Semaphore>,
    body_timeout: Option<Duration>,
    metadata: serde_json::Value,
    multipart: Option<MultipartAdapter>,
    dm1_defaults: dm1_body::Defaults,
}

impl ServiceState {
    fn is_ready(&self) -> bool {
        self.healthy.load(Ordering::Acquire) && !self.routing.is_poisoned()
    }

    // Bound the whole upload, including all multipart fields. Inference and
    // queueing are outside this deadline even though they retain the permit.
    async fn read_body<T>(&self, read: impl Future<Output = T>) -> Result<T, ApiError> {
        match self.body_timeout {
            Some(limit) => tokio::time::timeout(limit, read)
                .await
                .map_err(|_| error(StatusCode::REQUEST_TIMEOUT, "request body timed out")),
            None => Ok(read.await),
        }
    }

    async fn read_json<T: serde::de::DeserializeOwned>(
        &self,
        request: Request,
    ) -> Result<Json<T>, Response> {
        self.read_body(Json::from_request(request, self))
            .await
            .map_err(IntoResponse::into_response)?
            .map_err(IntoResponse::into_response)
    }

    fn available_worker(&self) -> usize {
        // Prefer idle owners, with a lock-free round robin to break ties.
        let start = self.next.fetch_add(1, Ordering::Relaxed) % self.workers.len();
        (0..self.workers.len())
            .map(|offset| (start + offset) % self.workers.len())
            .min_by_key(|&index| {
                std::cmp::Reverse(self.workers[index].capacity.available_permits())
            })
            .unwrap()
    }

    fn route_update(&self, index: usize, event: RouteEvent) -> RouteUpdate {
        RouteUpdate {
            routing: self.routing.clone(),
            index,
            capacity: self.session_capacity,
            event,
        }
    }

    fn submit_routed(
        &self,
        operation: Operation,
        event: Option<RouteEvent>,
    ) -> Result<Reply, ApiError> {
        if let Some(event) = event {
            // Publish named work and its affinity under the same lock. An owner
            // that completes immediately can then update the new entry safely.
            let id = event.session_id().expect("named route update").to_owned();
            let mut routing = lock_routing(&self.routing)?;
            let index = routing
                .sessions
                .get(&id)
                .map_or_else(|| self.available_worker(), |entry| entry.index);
            let worker = &self.workers[index];
            let update = self.route_update(index, event);
            let result = worker.submit(operation, worker.reserve()?, Some(update))?;
            routing
                .sessions
                .entry(id)
                .or_insert(Affinity {
                    index,
                    pending: 0,
                    last_success: None,
                })
                .pending += 1;
            Ok(result)
        } else {
            // A call overlapping reset-all publication can fall on either side
            // of its owner's FIFO fence. Calls arriving during publication wait.
            let _barrier = if self.publishing_reset_all.load(Ordering::SeqCst) {
                Some(lock_routing(&self.routing)?)
            } else if self.routing.is_poisoned() {
                return Err(RoutingUnavailable.into());
            } else {
                None
            };
            let worker = &self.workers[self.available_worker()];
            worker.submit(operation, worker.reserve()?, None)
        }
    }
}

pub fn serve(bundle: Bundle, device: i32, address: SocketAddr) -> anyhow::Result<()> {
    serve_on(bundle, DeviceSelector::cuda(device)?, address)
}

pub fn serve_on(bundle: Bundle, device: DeviceSelector, address: SocketAddr) -> anyhow::Result<()> {
    let adapter = crate::adapters::find(bundle.string("/family")?)?;
    serve_registered(adapter, bundle, device, address)
}

/// Serve a selected registration while constructing its session on the owner
/// thread. The CLI and the default-registry facade share this dispatch path.
pub fn serve_registered(
    adapter: &'static crate::adapters::Adapter,
    bundle: Bundle,
    device: DeviceSelector,
    address: SocketAddr,
) -> anyhow::Result<()> {
    let dm1_defaults =
        if adapter.family == "dm1" && bundle.string("/model_id")? == dm1_wire::MODEL_ID {
            dm1_body::Defaults::from_env()?
        } else {
            Default::default()
        };
    let healthy = Arc::new(AtomicBool::new(true));
    let mut threads = Vec::new();
    let timeout = (adapter.family == "dm1").then_some(Duration::from_secs(180));
    let (progress, monitor) = watch::channel(None);
    let mut draining = None;
    // Senders are dropped before joining owners, including on a partial startup.
    let result = (|| -> anyhow::Result<()> {
        let mut workers = Vec::new();
        let mut stop_signals = Vec::new();
        let mut start = |index: usize| -> anyhow::Result<Ready> {
            let (worker, receiver) = Worker::channel();
            let (ready_tx, ready_rx) = mpsc::sync_channel(1);
            let (fatal_tx, fatal_rx) = oneshot::channel();
            let health = healthy.clone();
            let activity = timeout.map(|_| progress.clone());
            let bundle = bundle.clone();
            let name = if index == 0 {
                "dexinf-model".into()
            } else {
                format!("dexinf-model-{index}")
            };
            threads.push(std::thread::Builder::new().name(name).spawn(move || {
                run_worker(
                    || factory::load_replica(adapter, bundle, device, index),
                    receiver,
                    ready_tx,
                    fatal_tx,
                    health,
                    activity,
                )
            })?);
            workers.push(worker);
            stop_signals.push(fatal_rx);
            let ready = wait_for_model(ready_rx, timeout);
            if ready.as_ref().is_err_and(|err| err.is::<StartupTimeout>()) {
                // The owner may be in an uninterruptible CUDA call. Let the CLI exit
                // without joining it. A late loader sees its ready receiver closed.
                threads.pop();
            }
            ready
        };
        let ready = start(0)?;
        anyhow::ensure!(ready.replica_count > 0, "invalid model replica count");
        for index in 1..ready.replica_count {
            let replica = start(index)?;
            anyhow::ensure!(
                replica.replica_count == ready.replica_count
                    && serde_json::to_value(&replica.capabilities)?
                        == serde_json::to_value(&ready.capabilities)?,
                "replica capabilities differ from primary"
            );
        }
        anyhow::ensure!(
            healthy.load(Ordering::Acquire),
            "model worker exited during startup"
        );
        let state = Arc::new(ServiceState {
            workers,
            max_body_bytes: ready.max_body_bytes,
            routing: Arc::default(),
            session_capacity: ready.session_capacity,
            next: AtomicUsize::new(0),
            publishing_reset_all: AtomicBool::new(false),
            capabilities: ready.capabilities,
            healthy: healthy.clone(),
            body_permits: Arc::new(Semaphore::new(8)),
            body_timeout: timeout,
            metadata: ready.metadata,
            multipart: ready.multipart,
            dm1_defaults,
        });
        let executor = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()?;
        executor.block_on(async {
            let listener = tokio::net::TcpListener::bind(address).await?;
            let mut terminate =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
            let serving = serve_http(
                listener,
                router(state),
                stop_signals,
                terminate.recv(),
                timeout,
                &mut draining,
            );
            if let Some(limit) = timeout {
                tokio::select! {
                    result = serving => result?,
                    _ = stalled(monitor, limit) => {
                        // A blocked driver call cannot be safely unwound. Stop
                        // serving and let the process supervisor replace the CLI.
                        threads.clear();
                        anyhow::bail!("DM1 inference stalled for {limit:?}, stopping service");
                    }
                }
            } else {
                serving.await?;
            }
            Ok(())
        })
    })();
    // HTTP drain and CUDA teardown share the same shutdown budget. A
    // disconnected client's in-flight native call can have an earlier start.
    let started = draining.into_iter().chain(*progress.borrow()).min();
    let joined = join_workers(threads, started, timeout);
    result?;
    joined?;
    anyhow::ensure!(
        healthy.load(Ordering::Acquire),
        "native model execution failed; service stopped"
    );
    Ok(())
}

async fn serve_http(
    listener: tokio::net::TcpListener,
    app: Router,
    stop_signals: Vec<oneshot::Receiver<()>>,
    terminate: impl Future,
    timeout: Option<Duration>,
    draining: &mut Option<Instant>,
) -> anyhow::Result<()> {
    // A panic also closes that worker's oneshot.
    let mut stops = tokio::task::JoinSet::new();
    for signal in stop_signals {
        stops.spawn(signal);
    }
    let (stop, signal) = oneshot::channel();
    let server = axum::serve(listener, app).with_graceful_shutdown(async move {
        let _ = signal.await;
    });
    let mut serving = std::future::IntoFuture::into_future(server);
    tokio::select! {
        result = &mut serving => return result.map_err(Into::into),
        _ = tokio::signal::ctrl_c() => {},
        _ = terminate => {},
        _ = stops.join_next() => {},
    }
    let started = Instant::now();
    *draining = Some(started);
    let _ = stop.send(());
    // Axum waits for every connection, including clients that cannot drain.
    if let Some(limit) = timeout {
        tokio::time::timeout_at((started + limit).into(), serving)
            .await
            .context("DM1 HTTP shutdown timed out, stopping service")??;
    } else {
        serving.await?;
    }
    Ok(())
}

fn join_workers(
    threads: Vec<std::thread::JoinHandle<()>>,
    started: Option<Instant>,
    timeout: Option<Duration>,
) -> anyhow::Result<()> {
    if threads.is_empty() {
        return Ok(());
    }
    let join = move || {
        let mut failed = false;
        for thread in threads {
            failed |= thread.join().is_err();
        }
        anyhow::ensure!(!failed, "model execution thread panicked");
        Ok(())
    };
    let Some(limit) = timeout else {
        return join();
    };
    let deadline = started.unwrap_or_else(Instant::now) + limit;
    // A native call or its CUDA teardown may never return. Leave the blocked
    // threads to process exit so the supervisor can replace the CLI.
    let (done, wait) = mpsc::sync_channel(1);
    std::thread::Builder::new()
        .name("dexinf-join".into())
        .spawn(move || {
            let _ = done.send(join());
        })?;
    wait.recv_timeout(deadline.saturating_duration_since(Instant::now()))
        .context("DM1 worker shutdown timed out, stopping service")?
}

#[derive(Debug)]
struct StartupTimeout(Duration);
impl std::fmt::Display for StartupTimeout {
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(fmt, "model startup timed out after {:?}", self.0)
    }
}
impl std::error::Error for StartupTimeout {}

fn wait_for_model(
    receiver: mpsc::Receiver<anyhow::Result<Ready>>,
    timeout: Option<Duration>,
) -> anyhow::Result<Ready> {
    match timeout {
        Some(limit) => match receiver.recv_timeout(limit) {
            Ok(result) => result,
            Err(mpsc::RecvTimeoutError::Timeout) => Err(StartupTimeout(limit).into()),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                anyhow::bail!("model thread exited during startup")
            }
        },
        None => receiver
            .recv()
            .context("model thread exited during startup")?,
    }
}

fn router(state: Arc<ServiceState>) -> Router {
    let router = Router::new().route("/v1/model", get(model));
    let router = if dm1_wire::is_flash(&state.capabilities) {
        dm1_flash::routes(router)
    } else {
        router
            .route("/v1/infer", post(infer))
            .route(
                "/v1/reset_session",
                post(reset_http).layer(DefaultBodyLimit::max(64 * 1024)),
            )
            .route("/process_frame", post(process_frame))
            .route("/health", get(health))
            .route("/ready", get(health))
    };
    router
        .layer(DefaultBodyLimit::max(state.max_body_bytes))
        .with_state(state)
}

struct Ready {
    session_capacity: usize,
    capabilities: Capabilities,
    metadata: serde_json::Value,
    multipart: Option<MultipartAdapter>,
    replica_count: usize,
    max_body_bytes: usize,
}

async fn stalled(mut progress: watch::Receiver<Option<Instant>>, limit: Duration) {
    loop {
        let active = *progress.borrow_and_update();
        if let Some(start) = active {
            let deadline = tokio::time::Instant::from_std(start + limit);
            if tokio::time::timeout_at(deadline, progress.changed())
                .await
                .is_err()
                && *progress.borrow() == active
            {
                return;
            }
        } else if progress.changed().await.is_err() {
            // The driver is no longer active. The normal shutdown path owns exit.
            std::future::pending::<()>().await;
        }
    }
}

fn run_worker(
    load: impl FnOnce() -> anyhow::Result<factory::Session>,
    receiver: mpsc::Receiver<Work>,
    ready: mpsc::SyncSender<anyhow::Result<Ready>>,
    fatal: oneshot::Sender<()>,
    healthy: Arc<AtomicBool>,
    progress: Option<watch::Sender<Option<Instant>>>,
) {
    let mut session = match load() {
        Ok(session) => session,
        Err(error) => {
            let _ = ready.send(Err(error));
            return;
        }
    };
    if ready
        .send(Ok(Ready {
            session_capacity: session.session_capacity(),
            capabilities: session.capabilities().clone(),
            metadata: session.metadata().clone(),
            multipart: session.multipart(),
            replica_count: session.replica_count(),
            max_body_bytes: session.max_http_body_bytes(),
        }))
        .is_err()
    {
        return;
    }
    while let Ok(work) = receiver.recv() {
        if !healthy.load(Ordering::Acquire) {
            return;
        }
        let observation = matches!(
            work.operation,
            Operation::Infer(_)
                | Operation::Dm1Flash(dm1_wire::Request {
                    operation: dm1_wire::RequestBody::Infer(_),
                    ..
                })
        );
        let expired = matches!(&work.operation, Operation::Dm1Query(_, deadline) if Instant::now() >= *deadline);
        if expired
            || ((observation || matches!(work.operation, Operation::Dm1Query(..)))
                && work.completion.reply.is_closed())
        {
            if let Some(update) = work.completion.route
                && update.apply(false).is_err()
            {
                healthy.store(false, Ordering::Release);
                return;
            }
            continue;
        }
        if !matches!(work.operation, Operation::Reset(_))
            && let Some(activity) = &progress
        {
            activity.send_replace(Some(Instant::now()));
        }
        let result = match work.operation {
            Operation::Infer(requests) => {
                // One transport batch stays on its owner through completion.
                requests
                    .into_iter()
                    .map(|request| match request {
                        WorkRequest::Encoded(request) => session.infer(request),
                        WorkRequest::Prepared(request) => session.infer_preprocessed(request),
                        WorkRequest::Multipart { fields, session_id } => {
                            session.infer_multipart(fields, session_id)
                        }
                    })
                    .collect::<anyhow::Result<_>>()
                    .map(WorkReply::Actions)
            }
            Operation::Reset(id) => session
                .reset_session(id.as_deref())
                .map(|()| WorkReply::Actions(Vec::new())),
            Operation::Dm1Query(request, _) => {
                dm1_infer::query_response(&mut session, request).map(WorkReply::Dm1Flash)
            }
            Operation::Dm1Flash(request) => session.dm1_flash(request).map(WorkReply::Dm1Flash),
        };
        if let Some(activity) = &progress {
            activity.send_replace(None);
        }
        let failed = result.as_ref().is_err_and(factory::is_fatal);
        if failed {
            healthy.store(false, Ordering::Release);
        }
        work.completion.finish(result);
        if failed {
            if progress.is_some() {
                // Release DM1 queued replies before a potentially blocking CUDA drop.
                drop(receiver);
            }
            let _ = fatal.send(());
            return;
        }
    }
}

async fn model(
    State(state): State<Arc<ServiceState>>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let invalid = || error(StatusCode::INTERNAL_SERVER_ERROR, "invalid model metadata");
    let mut result = serde_json::to_value(&state.capabilities).map_err(|_| invalid())?;
    result
        .as_object_mut()
        .ok_or_else(invalid)?
        .extend(state.metadata.as_object().ok_or_else(invalid)?.clone());
    Ok(Json(result))
}
async fn health(State(state): State<Arc<ServiceState>>) -> (StatusCode, Json<serde_json::Value>) {
    let healthy = state.is_ready();
    (
        if healthy {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        Json(
            serde_json::json!({"status":if healthy {"ready"} else {"failed"},"model_id":state.capabilities.model_id,"bundle_sha256":state.capabilities.bundle_sha256,"candidate":state.capabilities.candidate}),
        ),
    )
}
type ApiError = (StatusCode, Json<serde_json::Value>);
fn error(status: StatusCode, message: &str) -> ApiError {
    (status, Json(serde_json::json!({"error":message})))
}
async fn infer(State(state): State<Arc<ServiceState>>, request: Request) -> Response {
    let start = Instant::now();
    let is_multipart = request
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(';').next())
        .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("multipart/form-data"));
    if is_multipart {
        return match Multipart::from_request(request, &state).await {
            Ok(multipart) => multipart_inference(&state, multipart, false, start)
                .await
                .into_response(),
            Err(rejection) => rejection.into_response(),
        };
    }
    // DM1 history may span 96 MiB. Share admission with multipart before
    // buffering JSON, and retain the permit through queueing and execution.
    let _body_permit = if state.capabilities.family == "dm1" {
        match state.body_permits.clone().try_acquire_owned() {
            Ok(permit) => Some(permit),
            Err(_) => {
                return error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "too many inference requests",
                )
                .into_response();
            }
        }
    } else {
        None
    };
    let Json(input) = match state.read_json(request).await {
        Ok(input) => input,
        Err(response) => return response,
    };
    execute(&state, vec![WorkRequest::Encoded(input)])
        .await
        .map(|mut outputs| {
            record_http_time(&state, &mut outputs, start);
            Json(outputs.remove(0))
        })
        .into_response()
}

fn validate_request(state: &ServiceState, request: &InferenceRequest) -> Result<(), ApiError> {
    if request
        .expected_bundle_sha256
        .as_ref()
        .is_some_and(|expected| expected != &state.capabilities.bundle_sha256)
    {
        return Err(error(
            StatusCode::CONFLICT,
            "expected_bundle_sha256 differs from loaded model",
        ));
    }
    if state.session_capacity == 0 && request.has_session_options() {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "Session, history, CoT and seed options are unsupported by this model",
        ));
    }
    if request.schema_version != 1
        || request.instruction.trim().is_empty()
        || request.state.len() != state.capabilities.state_dim
        || !request.state.iter().all(|v| v.is_finite())
    {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "invalid request schema or state",
        ));
    }
    if request.images.len() != state.capabilities.cameras.len()
        || !state
            .capabilities
            .cameras
            .iter()
            .all(|name| request.images.contains_key(name))
    {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "image camera names differ from loaded model",
        ));
    }
    Ok(())
}

async fn execute(
    state: &ServiceState,
    requests: Vec<WorkRequest>,
) -> Result<Vec<ActionChunk>, ApiError> {
    for request in &requests {
        if let WorkRequest::Encoded(request) = request {
            validate_request(state, request)?;
        }
    }
    let session_id = |request: &WorkRequest| match request {
        WorkRequest::Encoded(request) => request.session_id.clone(),
        WorkRequest::Multipart { session_id, .. } => session_id.clone(),
        WorkRequest::Prepared(_) => None,
    };
    let id = requests.first().and_then(session_id);
    if requests.is_empty() || requests.iter().skip(1).any(|r| session_id(r) != id) {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "transport batch must contain one session",
        ));
    }
    check_session_id(id.as_deref())?;
    let result =
        state.submit_routed(Operation::Infer(requests), id.map(RouteEvent::Observation))?;
    receive(result).await
}

async fn receive(result: Reply) -> Result<Vec<ActionChunk>, ApiError> {
    match receive_worker(result).await? {
        WorkReply::Actions(actions) => Ok(actions),
        WorkReply::Dm1Flash(_) => unreachable!("DM1-Flash reply to an unscoped request"),
    }
}

async fn receive_worker(result: Reply) -> Result<WorkReply, ApiError> {
    result
        .await
        .map_err(|_| {
            error(
                StatusCode::SERVICE_UNAVAILABLE,
                "model execution thread stopped",
            )
        })?
        .map_err(inference_error)
}

fn check_session_id(id: Option<&str>) -> Result<(), ApiError> {
    if id.is_some_and(|id| id.trim().is_empty()) {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "session_id must be nonblank",
        ));
    }
    Ok(())
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ResetRequest {
    schema_version: Option<u32>,
    #[serde(default, deserialize_with = "reset_session_id")]
    session_id: Option<String>,
    #[serde(default)]
    all: bool,
    expected_bundle_sha256: Option<String>,
}

// A missing ID is allowed only with an explicit all-session reset. A supplied
// ID must be a string, even when the caller also passes "all": true.
fn reset_session_id<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    serde::Deserialize::deserialize(deserializer).map(Some)
}

async fn reset_http(State(state): State<Arc<ServiceState>>, request: Request) -> Response {
    match state.read_json(request).await {
        Ok(reset) => reset_session(State(state), reset).await.into_response(),
        Err(response) => response,
    }
}

async fn reset_session(
    State(state): State<Arc<ServiceState>>,
    Json(reset): Json<ResetRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if reset.schema_version.is_some_and(|v| v != 1) {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "invalid reset schema version",
        ));
    }
    if reset
        .expected_bundle_sha256
        .as_ref()
        .is_some_and(|hash| *hash != state.capabilities.bundle_sha256)
    {
        return Err(error(
            StatusCode::CONFLICT,
            "expected_bundle_sha256 differs from loaded model",
        ));
    }
    let id = reset.session_id.as_deref();
    if id.is_some() == reset.all {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "Specify one session_id or explicitly set all to true",
        ));
    }
    check_session_id(id)?;
    if state.session_capacity == 0 {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "Session reset is unsupported by this model",
        ));
    }
    let results = {
        let mut routing = lock_routing(&state.routing)?;
        let indices: Vec<_> = match id {
            Some(id) => routing
                .sessions
                .get(id)
                .map(|entry| entry.index)
                .into_iter()
                .collect(),
            None => (0..state.workers.len()).collect(),
        };
        // Reserve every target before publishing any reset, so a full queue
        // cannot cause an ordinary reset-all to complete only partially.
        let mut reserved = Vec::new();
        for index in indices {
            reserved.push((index, state.workers[index].reserve()?));
        }
        if id.is_none() {
            state.publishing_reset_all.store(true, Ordering::SeqCst);
        }
        let results: Result<Vec<_>, ApiError> = reserved
            .into_iter()
            .map(|(index, permit)| {
                let update = state.route_update(index, RouteEvent::Reset(reset.session_id.clone()));
                state.workers[index].submit(
                    Operation::Reset(reset.session_id.clone()),
                    permit,
                    Some(update),
                )
            })
            .collect();
        if id.is_none() {
            state.publishing_reset_all.store(false, Ordering::SeqCst);
        }
        let results = results?;
        if let Some(entry) = id.and_then(|id| routing.sessions.get_mut(id)) {
            entry.pending += 1;
        }
        results
    };
    for result in results {
        receive(result).await?;
    }
    Ok(Json(serde_json::json!({
        "schema_version": 1, "ok": true, "session_id": id,
        "bundle_sha256": state.capabilities.bundle_sha256,
    })))
}

pub(crate) fn inference_error(error_value: anyhow::Error) -> ApiError {
    if error_value.is::<RoutingUnavailable>() {
        return RoutingUnavailable.into();
    }
    if !factory::is_fatal(&error_value) {
        if error_value.is::<dexinf_core::RequestValidationError>() {
            return error(StatusCode::BAD_REQUEST, &error_value.to_string());
        }
        if let Some(incomplete) = error_value.downcast_ref::<factory::IncompleteModelResponse>() {
            return error(StatusCode::INTERNAL_SERVER_ERROR, &incomplete.to_string());
        }
    }
    eprintln!("native inference failed: {error_value:#}");
    error(StatusCode::INTERNAL_SERVER_ERROR, "native inference failed")
}

/// Public Dexbotic Benchmark legacy transport.
async fn process_frame(
    State(state): State<Arc<ServiceState>>,
    multipart: Multipart,
) -> Result<Response, ApiError> {
    multipart_inference(&state, multipart, true, Instant::now()).await
}

async fn multipart_inference(
    state: &ServiceState,
    multipart: Multipart,
    legacy_response: bool,
    start: Instant,
) -> Result<Response, ApiError> {
    let adapter = state.multipart.ok_or_else(|| {
        error(
            StatusCode::BAD_REQUEST,
            "benchmark multipart is not supported by this adapter",
        )
    })?;
    // Bound CPU preprocessing and decoded-image memory before parsing a body.
    // Keep the permit until the model result is returned.
    let _permit = state
        .body_permits
        .clone()
        .try_acquire_owned()
        .map_err(|_| {
            error(
                StatusCode::SERVICE_UNAVAILABLE,
                "too many multipart requests",
            )
        })?;
    let fields = state.read_body(read_multipart(multipart)).await??;
    let work = (adapter.prepare)(fields, &state.capabilities)
        .map_err(|error_value| error(StatusCode::BAD_REQUEST, &error_value.to_string()))?;
    if !legacy_response && work.requests.len() != 1 {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "/v1/infer accepts one observation",
        ));
    }
    let mut outputs = execute(state, work.requests).await?;
    record_http_time(state, &mut outputs, start);
    if !legacy_response {
        return Ok(Json(outputs.remove(0)).into_response());
    }
    let body =
        (adapter.respond)(outputs, work.batched, &state.capabilities).map_err(inference_error)?;
    Ok((
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        body,
    )
        .into_response())
}

async fn read_multipart(
    mut multipart: Multipart,
) -> Result<Vec<crate::robotwin_wire::Field>, ApiError> {
    let mut fields = Vec::new();
    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|err| error(err.status(), "invalid multipart body"))?
    {
        let name = field
            .name()
            .ok_or_else(|| error(StatusCode::BAD_REQUEST, "multipart field has no name"))?
            .to_owned();
        let is_file = field.file_name().is_some();
        // Assemble directly into the owned request buffer. Axum's field
        // collector would leave a second full-size copy for raw history.
        let mut bytes = Vec::new();
        while let Some(chunk) = field
            .chunk()
            .await
            .map_err(|err| error(err.status(), "invalid multipart field"))?
        {
            bytes.extend_from_slice(&chunk);
        }
        fields.push(crate::robotwin_wire::Field {
            name,
            is_file,
            bytes,
        });
        if fields.len() > 64 {
            return Err(error(StatusCode::BAD_REQUEST, "too many multipart fields"));
        }
    }
    Ok(fields)
}

fn record_http_time(state: &ServiceState, outputs: &mut [ActionChunk], start: Instant) {
    if state.capabilities.family == "dm1" {
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
        for output in outputs {
            output.timings.insert("server_ms".into(), elapsed_ms);
        }
    }
}

#[cfg(test)]
#[path = "server_tests.rs"]
mod tests;
