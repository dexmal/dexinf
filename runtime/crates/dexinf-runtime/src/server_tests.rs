use super::*;
use crate::factory::tests::{Events, request, session};

#[test]
fn worker_owns_create_execute_drop_and_stops_queued_calls_after_failure() {
    let (worker, receiver) = Worker::channel();
    let (ready_tx, ready_rx) = mpsc::sync_channel(1);
    let (fatal_tx, fatal_rx) = oneshot::channel();
    let healthy = Arc::new(AtomicBool::new(true));
    let events = Events::default();
    let mut results = Vec::new();
    let id = "cancelled-first-observation".to_owned();
    let routing = Arc::new(Mutex::new(Routing::default()));
    routing.lock().unwrap().sessions.insert(
        id.clone(),
        Affinity {
            index: 0,
            pending: 1,
            last_success: None,
        },
    );
    let canceled = worker
        .submit(
            Operation::Infer(vec![WorkRequest::Encoded(request("cancelled"))]),
            worker.reserve().unwrap(),
            Some(RouteUpdate {
                routing: routing.clone(),
                index: 0,
                capacity: 2,
                event: RouteEvent::Observation(id),
            }),
        )
        .unwrap();
    drop(canceled);
    // Populate the queue before starting so the final request is definitely pending.
    for instruction in ["first", "bad-image", "third", "fatal", "must-not-run"] {
        let receive = worker
            .submit(
                Operation::Infer(vec![WorkRequest::Encoded(request(instruction))]),
                worker.reserve().unwrap(),
                None,
            )
            .unwrap();
        results.push(receive);
    }
    let worker_events = events.clone();
    let (activity, monitor) = watch::channel(None);
    let worker_health = healthy.clone();
    let thread = std::thread::spawn(move || {
        run_worker(
            || Ok(session(worker_events)),
            receiver,
            ready_tx,
            fatal_tx,
            worker_health,
            Some(activity),
        )
    });
    let ready = ready_rx.recv().unwrap().unwrap();
    assert_eq!(ready.capabilities.model_id, "fake");
    let mut results = results.into_iter();
    assert!(results.next().unwrap().blocking_recv().unwrap().is_ok());
    let rejected = results
        .next()
        .unwrap()
        .blocking_recv()
        .unwrap()
        .unwrap_err();
    assert_eq!(inference_error(rejected).0, StatusCode::BAD_REQUEST);
    assert!(results.next().unwrap().blocking_recv().unwrap().is_ok());
    let fatal = results
        .next()
        .unwrap()
        .blocking_recv()
        .unwrap()
        .unwrap_err();
    assert!(factory::is_fatal(&fatal));
    assert_eq!(inference_error(fatal).0, StatusCode::INTERNAL_SERVER_ERROR);
    fatal_rx.blocking_recv().unwrap();
    assert!(monitor.borrow().is_none());
    assert!(matches!(
        results.next().unwrap().try_recv(),
        Err(oneshot::error::TryRecvError::Closed)
    ));
    thread.join().unwrap();
    assert!(!healthy.load(Ordering::Acquire));
    assert!(routing.lock().unwrap().sessions.is_empty());
    let events = events.lock().unwrap();
    assert_eq!(
        events.iter().map(|(event, _)| *event).collect::<Vec<_>>(),
        ["create", "infer", "infer", "infer", "infer", "drop"]
    );
    assert!(events.iter().all(|(_, owner)| *owner == events[0].1));
    assert_ne!(events[0].1, std::thread::current().id());
    drop(worker);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_sessions_use_distinct_owners_and_reset_runs_in_order() {
    use std::time::Duration;
    let (first, first_queue) = Worker::channel();
    let (second, second_queue) = Worker::channel();
    let state = Arc::new(ServiceState {
        workers: vec![first, second],
        max_body_bytes: 1024,
        routing: Arc::default(),
        session_capacity: 32,
        next: AtomicUsize::new(0),
        publishing_reset_all: AtomicBool::new(false),
        capabilities: session(Default::default()).capabilities().clone(),
        healthy: Arc::new(AtomicBool::new(true)),
        body_permits: Arc::new(Semaphore::new(8)),
        body_timeout: None,
        metadata: serde_json::json!({}),
        multipart: None,
        dm1_defaults: Default::default(),
    });
    let enqueue = |id: Option<&str>| {
        let state = state.clone();
        let mut input = request("observe");
        input.session_id = id.map(str::to_owned);
        tokio::spawn(async move { execute(&state, vec![WorkRequest::Encoded(input)]).await })
    };
    let dequeue =
        |queue: &mpsc::Receiver<Work>| queue.recv_timeout(Duration::from_secs(3)).unwrap();
    let infer = enqueue(Some("episode-1"));
    let first_infer = dequeue(&first_queue);
    let concurrent = enqueue(Some("episode-2"));
    let second_infer = dequeue(&second_queue); // First response is still outstanding.
    let next = enqueue(Some("episode-1"));
    let same_session = dequeue(&first_queue);
    let reset = |id: Option<&str>| {
        let state = state.clone();
        let reset = ResetRequest {
            schema_version: Some(1),
            session_id: id.map(str::to_owned),
            all: id.is_none(),
            expected_bundle_sha256: Some("test-bundle".into()),
        };
        tokio::spawn(async move { reset_session(State(state), Json(reset)).await })
    };
    let resetting = reset(Some("episode-1"));
    let first_reset = dequeue(&first_queue);
    assert!(matches!(first_reset.operation, Operation::Reset(Some(ref id)) if id == "episode-1"));
    // Calls for this episode queue behind its reset; the other owner remains
    // available while the reset acknowledgment and earlier inference are pending.
    let after_reset = enqueue(Some("episode-1"));
    let same_after_reset = dequeue(&first_queue);
    let independent = enqueue(Some("episode-2"));
    let other_after_reset = dequeue(&second_queue);
    for work in [
        first_infer,
        second_infer,
        same_session,
        first_reset,
        same_after_reset,
        other_after_reset,
    ] {
        work.completion.finish(Ok(WorkReply::Actions(vec![])));
    }
    infer.await.unwrap().unwrap();
    concurrent.await.unwrap().unwrap();
    next.await.unwrap().unwrap();
    let response = resetting.await.unwrap().unwrap();
    assert_eq!(response.0["session_id"], "episode-1");
    after_reset.await.unwrap().unwrap();
    independent.await.unwrap().unwrap();
    assert_eq!(state.routing.lock().unwrap().sessions["episode-1"].index, 0);
    // Malformed reset requests must never reach either session owner.
    for body in [
        r#"{"session_id":null}"#,
        r#"{"session_id":null,"all":true}"#,
    ] {
        assert!(serde_json::from_str::<ResetRequest>(body).is_err());
    }
    for body in [
        "{}",
        r#"{"all":false}"#,
        r#"{"session_id":" "}"#,
        r#"{"session_id":"episode-1","all":true}"#,
    ] {
        let invalid = serde_json::from_str(body).unwrap();
        let result = reset_session(State(state.clone()), Json(invalid)).await;
        assert_eq!(result.unwrap_err().0, StatusCode::BAD_REQUEST);
    }
    assert!(first_queue.try_recv().is_err() && second_queue.try_recv().is_err());
    assert_eq!(state.routing.lock().unwrap().sessions.len(), 2);
    let all = reset(None);
    for queue in [&first_queue, &second_queue] {
        let work = dequeue(queue);
        assert!(matches!(work.operation, Operation::Reset(None)));
        work.completion.finish(Ok(WorkReply::Actions(vec![])));
    }
    assert_eq!(all.await.unwrap().unwrap().0["ok"], true);
    assert!(state.routing.lock().unwrap().sessions.is_empty());
    let anonymous1 = enqueue(None);
    let work1 = dequeue(&first_queue);
    let anonymous2 = enqueue(None);
    let work2 = dequeue(&second_queue);
    for work in [work1, work2] {
        work.completion.finish(Ok(WorkReply::Actions(vec![])));
    }
    anonymous1.await.unwrap().unwrap();
    anonymous2.await.unwrap().unwrap();
}

#[tokio::test]
async fn v1_infer_accepts_json_and_multipart_with_the_same_action_contract() {
    use crate::{robotwin_wire::Field, transport::MultipartWork};
    use axum::body::{Body, to_bytes};

    fn prepare(fields: Vec<Field>, _: &Capabilities) -> anyhow::Result<MultipartWork> {
        anyhow::ensure!(fields.len() == 1 && fields[0].name == "instruction");
        let instruction = std::str::from_utf8(&fields[0].bytes)?;
        Ok(MultipartWork {
            requests: vec![WorkRequest::Encoded(request(instruction))],
            batched: false,
        })
    }
    let (worker, receiver) = Worker::channel();
    let (ready_tx, ready_rx) = mpsc::sync_channel(1);
    let (fatal, _fatal_rx) = oneshot::channel();
    let healthy = Arc::new(AtomicBool::new(true));
    let worker_health = healthy.clone();
    let thread = std::thread::spawn(move || {
        run_worker(
            || Ok(session(Default::default())),
            receiver,
            ready_tx,
            fatal,
            worker_health,
            None,
        )
    });
    let ready = ready_rx.recv().unwrap().unwrap();
    let state = Arc::new(ServiceState {
        workers: vec![worker],
        max_body_bytes: ready.max_body_bytes,
        routing: Arc::default(),
        session_capacity: ready.session_capacity,
        next: AtomicUsize::new(0),
        publishing_reset_all: AtomicBool::new(false),
        capabilities: ready.capabilities,
        healthy,
        body_permits: Arc::new(Semaphore::new(8)),
        body_timeout: None,
        metadata: ready.metadata,
        multipart: Some(MultipartAdapter {
            prepare,
            respond: crate::robotwin_wire::respond,
        }),
        dm1_defaults: Default::default(),
    });
    let incomplete = Request::post("/v1/infer")
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::to_string(&request("incomplete-response")).unwrap(),
        ))
        .unwrap();
    let response = infer(State(state.clone()), incomplete).await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&bytes).unwrap(),
        serde_json::json!({"error": "incomplete model response"})
    );
    assert!(state.healthy.load(Ordering::Acquire));
    let inputs = [
        ("application/json", serde_json::to_string(&request("json")).unwrap(), "json"),
        ("multipart/form-data; boundary=example", "--example\r\nContent-Disposition: form-data; name=\"instruction\"\r\n\r\nupload\r\n--example--\r\n".into(), "upload"),
    ];
    for (content_type, body, id) in inputs {
        let req = Request::post("/v1/infer")
            .header(CONTENT_TYPE, content_type)
            .body(Body::from(body))
            .unwrap();
        let response = infer(State(state.clone()), req).await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
        let output: ActionChunk = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(output.request_id.as_deref(), Some(id));
        assert_eq!(output.shape, [1, 1]);
        assert_eq!(output.model_id, "fake");
    }
    // Invalid first observations never create affinity. Only the same last
    // successful episodes as the worker remain pinned after LRU eviction.
    for i in 0..12 {
        let mut input = request("bad-image");
        input.session_id = Some(format!("invalid-{i}"));
        assert_eq!(
            execute(&state, vec![WorkRequest::Encoded(input)])
                .await
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );
    }
    assert!(state.routing.lock().unwrap().sessions.is_empty());
    for id in ["one", "two", "one", "three"] {
        let mut input = request("ok");
        input.session_id = Some(id.into());
        execute(&state, vec![WorkRequest::Encoded(input)])
            .await
            .unwrap();
    }
    {
        let routing = state.routing.lock().unwrap();
        assert_eq!(routing.sessions.len(), 2);
        assert!(routing.sessions.contains_key("one") && routing.sessions.contains_key("three"));
    }
    let mismatch = ResetRequest {
        schema_version: Some(1),
        session_id: None,
        all: true,
        expected_bundle_sha256: Some("other".into()),
    };
    assert_eq!(
        reset_session(State(state.clone()), Json(mismatch))
            .await
            .unwrap_err()
            .0,
        StatusCode::CONFLICT
    );
    drop(state);
    thread.join().unwrap();
}

#[test]
fn stalled_loader_cannot_block_readiness_or_publish_late() {
    let (tx, rx) = mpsc::sync_channel(1);
    let (resume, resume_rx) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        resume_rx.recv().unwrap();
        assert!(tx.send(Err(anyhow::anyhow!("late"))).is_err());
    });
    let Err(error) = wait_for_model(rx, Some(Duration::from_millis(5))) else {
        panic!("stalled loader reported success");
    };
    assert!(error.is::<StartupTimeout>());
    resume.send(()).unwrap();
    handle.join().unwrap();
}

pub(super) fn dm1_state(workers: Vec<Worker>) -> Arc<ServiceState> {
    let model = session(Default::default());
    let mut caps = model.capabilities().clone();
    caps.family = "dm1".into();
    Arc::new(ServiceState {
        workers,
        max_body_bytes: 96 << 20,
        routing: Arc::default(),
        session_capacity: 1,
        next: AtomicUsize::new(0),
        publishing_reset_all: AtomicBool::new(false),
        capabilities: caps,
        healthy: Arc::new(AtomicBool::new(true)),
        body_permits: Arc::new(Semaphore::new(8)),
        body_timeout: Some(Duration::from_millis(30)),
        metadata: serde_json::Value::Null,
        multipart: crate::adapters::dm1::ADAPTER.multipart,
        dm1_defaults: Default::default(),
    })
}

#[tokio::test]
async fn unavailable_routing_rejects_work_and_marks_the_service_unready() {
    let (worker, queue) = Worker::channel();
    let state = dm1_state(vec![worker]);
    let named = || Some(RouteEvent::Observation("episode".into()));
    let observation = || Operation::Infer(vec![WorkRequest::Encoded(request("observe"))]);
    let admitted = state.submit_routed(observation(), named()).unwrap();
    let running = queue.recv().unwrap();

    let routing = state.routing.clone();
    assert!(
        std::thread::spawn(move || {
            let _guard = routing.lock().unwrap();
            panic!("simulated interrupted route update");
        })
        .join()
        .is_err()
    );

    assert_eq!(
        health(State(state.clone())).await.0,
        StatusCode::SERVICE_UNAVAILABLE
    );
    for event in [named(), None] {
        assert_eq!(
            state.submit_routed(observation(), event).unwrap_err().0,
            StatusCode::SERVICE_UNAVAILABLE
        );
    }
    let reset = serde_json::from_value(serde_json::json!({"all": true})).unwrap();
    assert_eq!(
        reset_session(State(state), Json(reset))
            .await
            .unwrap_err()
            .0,
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert!(queue.try_recv().is_err());

    running.completion.finish(Ok(WorkReply::Actions(vec![])));
    assert_eq!(
        receive_worker(admitted).await.unwrap_err().0,
        StatusCode::SERVICE_UNAVAILABLE
    );
}

#[tokio::test]
async fn model_metadata_requires_an_object_and_preserves_capabilities() {
    let mut state = dm1_state(vec![]);
    let err = model(State(state.clone())).await.unwrap_err();
    assert_eq!(err.0, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(err.1.0["error"], "invalid model metadata");
    Arc::get_mut(&mut state).unwrap().metadata = serde_json::json!({"tp_size": 2});
    let Json(info) = model(State(state)).await.unwrap();
    assert_eq!(info["bundle_sha256"], "test-bundle");
    assert_eq!(info["tp_size"], 2);
}

#[tokio::test]
async fn dm1_rejects_excess_json_before_reading_invalid_bodies() {
    use axum::body::Body;
    let state = dm1_state(vec![]);
    let body = || {
        Request::post("/v1/infer")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from("invalid"))
            .unwrap()
    };
    let full = state
        .body_permits
        .clone()
        .try_acquire_many_owned(8)
        .unwrap();
    for _ in 0..32 {
        assert_eq!(
            infer(State(state.clone()), body()).await.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
    }
    drop(full);
    assert_eq!(
        infer(State(state.clone()), body()).await.status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(state.body_permits.available_permits(), 8);
}

#[tokio::test]
async fn watchdog_ignores_idle_time_but_expires_an_active_native_call() {
    let (progress, monitor) = watch::channel(None);
    let wait = tokio::spawn(stalled(monitor, Duration::from_millis(5)));
    progress.send_replace(Some(Instant::now()));
    progress.send_replace(None);
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert!(!wait.is_finished());
    progress.send_replace(Some(Instant::now()));
    tokio::time::timeout(Duration::from_secs(1), wait)
        .await
        .unwrap()
        .unwrap();
}

#[test]
fn dm1_shutdown_preserves_the_watchdog_deadline_after_disconnect() {
    let (worker, queue) = Worker::channel();
    let reply = worker
        .submit(
            Operation::Infer(vec![WorkRequest::Encoded(request("stuck"))]),
            worker.reserve().unwrap(),
            None,
        )
        .unwrap();
    let work = queue.recv().unwrap();
    let limit = Duration::from_secs(3);
    let active = Instant::now() - limit;
    drop(reply);
    drop(worker);
    let (release, wait) = mpsc::channel();
    let blocked = std::thread::spawn(move || {
        assert!(work.completion.reply.is_closed());
        let _ = wait.recv_timeout(Duration::from_secs(1));
        work.completion.finish(Ok(WorkReply::Actions(vec![])));
    });
    // Resetting the watchdog on shutdown would let this worker finish.
    let err = join_workers(vec![blocked], Some(active), Some(limit)).unwrap_err();
    assert!(err.to_string().contains("shutdown timed out"));
    release.send(()).unwrap();
}

#[test]
fn shutdown_bounds_dm1_teardown_and_joins_healthy_workers() {
    let (release, wait) = mpsc::channel();
    let blocked = std::thread::spawn(move || {
        let _ = wait.recv_timeout(Duration::from_secs(3));
    });
    let err = join_workers(vec![blocked], None, Some(Duration::from_millis(10))).unwrap_err();
    assert!(err.to_string().contains("shutdown timed out"));
    release.send(()).unwrap();

    for timeout in [None, Some(Duration::from_secs(3))] {
        let (done, finished) = mpsc::channel();
        let healthy = std::thread::spawn(move || done.send(()).unwrap());
        join_workers(vec![healthy], None, timeout).unwrap();
        finished.try_recv().unwrap();
    }
}

pub(super) fn partial_upload(
    address: SocketAddr,
    path: &str,
    mime: &str,
    body: &str,
) -> std::net::TcpStream {
    use std::io::Write;
    let mut stream = std::net::TcpStream::connect(address).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    write!(
        stream,
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: {mime}\r\n\
         Content-Length: 4096\r\n\r\n{body}"
    )
    .unwrap();
    stream
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dm1_stalled_uploads_release_permits_without_timing_out_execution() {
    use std::io::{BufRead, BufReader};
    let (worker, queue) = Worker::channel();
    let state = dm1_state(vec![worker]);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let app = router(state.clone());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    for (path, mime, partial) in [
        ("/v1/infer", "application/json", "{"),
        ("/v1/reset_session", "application/json", "{"),
        ("/v1/infer", "multipart/form-data; boundary=x", "--x"),
        (
            "/process_frame",
            "multipart/form-data; boundary=x",
            "--x\r\nContent-Disposition: form-data; name=\"video\"\r\n\r\nabc",
        ),
    ] {
        let stream = partial_upload(address, path, mime, partial);
        let mut status = String::new();
        BufReader::new(stream).read_line(&mut status).unwrap();
        assert!(status.starts_with("HTTP/1.1 408 "), "{status}");
        assert_eq!(state.body_permits.available_permits(), 8);
        assert!(queue.try_recv().is_err());
    }
    server.abort();
    let input = request("slow-inference");
    let req = Request::post("/v1/infer")
        .header(CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(serde_json::to_vec(&input).unwrap()))
        .unwrap();
    let reply = tokio::spawn(infer(State(state.clone()), req));
    let work = queue.recv_timeout(Duration::from_secs(3)).unwrap();
    tokio::time::sleep(state.body_timeout.unwrap() * 2).await;
    assert_eq!(state.body_permits.available_permits(), 7);
    let output = session(Default::default()).infer(input).unwrap();
    work.completion.finish(Ok(WorkReply::Actions(vec![output])));
    assert_eq!(reply.await.unwrap().status(), StatusCode::OK);
    assert_eq!(state.body_permits.available_permits(), 8);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dm1_sigterm_and_fatal_bound_http_drain_before_join() {
    for fatal in [false, true] {
        let mut state = dm1_state(vec![]);
        // Keep the upload pending beyond the simulated shutdown deadline.
        Arc::get_mut(&mut state).unwrap().body_timeout = Some(Duration::from_secs(5));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = router(state.clone());
        let (sigterm, terminate) = oneshot::channel::<()>();
        let (failed, failure) = oneshot::channel();
        let limit = Duration::from_millis(30);
        let server = tokio::spawn(async move {
            let mut draining = None;
            let result = serve_http(
                listener,
                app,
                vec![failure],
                terminate,
                Some(limit),
                &mut draining,
            )
            .await;
            (result, draining)
        });
        let _slow = partial_upload(address, "/v1/infer", "application/json", "{");
        tokio::time::timeout(Duration::from_secs(2), async {
            while state.body_permits.available_permits() == 8 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        if fatal {
            failed.send(()).unwrap();
        } else {
            sigterm.send(()).unwrap();
        }
        let (result, draining) = tokio::time::timeout(Duration::from_secs(2), server)
            .await
            .unwrap()
            .unwrap();
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("HTTP shutdown timed out")
        );
        assert!(draining.unwrap().elapsed() >= limit);
        // No fresh grace period for the native owner after HTTP drain expires.
        let (release, wait) = mpsc::channel();
        let blocked = std::thread::spawn(move || {
            let _ = wait.recv_timeout(Duration::from_secs(2));
        });
        assert!(join_workers(vec![blocked], draining, Some(limit)).is_err());
        release.send(()).unwrap();
    }
}

pub(super) fn flash_state(workers: Vec<Worker>) -> Arc<ServiceState> {
    let mut state = dm1_state(workers);
    let state_mut = Arc::get_mut(&mut state).unwrap();
    state_mut.capabilities.model_id = dm1_wire::MODEL_ID.into();
    state_mut.capabilities.chunk_size = 50;
    state_mut.body_timeout = Some(Duration::from_secs(5));
    state_mut.metadata = serde_json::json!({
        "flash_modes": ["cot", "no_cot"],
        "flash_robots": dm1_wire::Robot::ALL.map(dm1_wire::Robot::as_str),
    });
    state
}
