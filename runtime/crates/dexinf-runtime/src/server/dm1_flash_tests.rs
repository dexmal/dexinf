use super::super::tests::{dm1_state, flash_state, partial_upload};
use super::*;
use axum::body::{Body, to_bytes};
use serde_json::json;

async fn send(app: &Router, request: Request) -> (StatusCode, Value) {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::{net::TcpStream, time::Duration};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let app = app.clone();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let (head, body) = request.into_parts();
    let body = to_bytes(body, dm1_wire::MAX_BODY_BYTES).await.unwrap();
    let reply = tokio::task::spawn_blocking(move || {
        let mut stream = TcpStream::connect(address).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        write!(
            stream,
            "{} {} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {}\r\n",
            head.method,
            head.uri,
            body.len(),
        )
        .unwrap();
        if let Some(mime) = head.headers.get(CONTENT_TYPE) {
            write!(stream, "Content-Type: {}\r\n", mime.to_str().unwrap()).unwrap();
        }
        stream.write_all(b"\r\n").unwrap();
        // Rejections are allowed before the server has received a complete body.
        let _ = stream.write_all(&body);
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let status = line
            .split_ascii_whitespace()
            .nth(1)
            .unwrap()
            .parse::<u16>()
            .unwrap();
        loop {
            line.clear();
            if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                break;
            }
        }
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).unwrap();
        (
            StatusCode::from_u16(status).unwrap(),
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    })
    .await
    .unwrap();
    server.abort();
    reply
}

fn post_request(path: &str, mime: &str, body: impl Into<Body>) -> Request {
    Request::post(path)
        .header(CONTENT_TYPE, mime)
        .body(body.into())
        .unwrap()
}

#[tokio::test]
async fn loads_scoped_flash_routes_only_for_the_flash_weights() {
    let flash = super::super::router(flash_state(vec![]));
    let historical = super::super::router(dm1_state(vec![]));
    let scoped = "/no_cot/piperx/tcp/health";
    let (code, scoped_health) =
        send(&flash, Request::get(scoped).body(Body::empty()).unwrap()).await;
    assert_eq!(code, StatusCode::OK);
    assert_eq!(scoped_health["response_shape"], json!([50, 14]));
    assert_eq!(scoped_health["enable_cot"], false);
    assert_eq!(
        send(
            &historical,
            Request::get(scoped).body(Body::empty()).unwrap()
        )
        .await
        .0,
        StatusCode::NOT_FOUND,
    );
    let (_, metadata) = send(
        &flash,
        Request::get("/no_cot/piperx/metadata")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(metadata["images"], json!(Robot::Piperx.cameras()));
    let (_, root_metadata) = send(
        &flash,
        Request::get("/piperx/metadata")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(root_metadata, metadata);

    for route in ["/v1/infer", "/process_frame"] {
        assert_eq!(
            send(&flash, post_request(route, "application/json", "{"))
                .await
                .0,
            StatusCode::SERVICE_UNAVAILABLE
        );
    }
    let body = || post_request("/v1/reset_session", "application/json", "{");
    assert_eq!(send(&flash, body()).await.0, StatusCode::NOT_FOUND);
    assert_ne!(send(&historical, body()).await.0, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn rejects_disabled_profiles_and_invalid_uploads_before_queueing() {
    let (worker, queue) = super::super::Worker::channel();
    let mut state = flash_state(vec![worker]);
    let state_mut = Arc::get_mut(&mut state).unwrap();
    state_mut.metadata = json!({
        "flash_robots": ["piperx"],
        "flash_modes": ["cot"],
        "flash_variable_vision": false,
    });
    state_mut.max_body_bytes = 1024 * 1024;
    let flash = super::super::router(state.clone());
    for (path, expected) in [
        ("/no_cot/piperx/tcp/health", StatusCode::SERVICE_UNAVAILABLE),
        ("/cot/franka/tcp/health", StatusCode::SERVICE_UNAVAILABLE),
        ("/cot/norobot/tcp/health", StatusCode::NOT_FOUND),
        ("/wrong/piperx/tcp/health", StatusCode::NOT_FOUND),
    ] {
        assert_eq!(
            send(&flash, Request::get(path).body(Body::empty()).unwrap())
                .await
                .0,
            expected
        );
    }
    let (status, body) = send(
        &flash,
        Request::get("/cot/piperx/tcp/health")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body["history_push_requires_synchronized_three_images"],
        true
    );
    assert_eq!(body["history_single_view"], false);
    let prefix = "/cot/piperx/tcp/start_episode";
    let type_urlencoded = "application/x-www-form-urlencoded";
    let type_multipart = "multipart/form-data; boundary=x";
    let oversized = format!("session_id={}", "0".repeat(dm1_wire::MAX_FORM_FIELD_BYTES));
    let too_many_fields = "enable_cot=true&".repeat(dm1_wire::MAX_FIELDS + 1);
    let big_part = format!(
        "--x\r\nContent-Disposition: form-data; name=\"text\"\r\n\r\n{}\r\n--x--\r\n",
        "0".repeat(dm1_wire::MAX_FORM_FIELD_BYTES + 1)
    );
    let sparse_history = "--x\r\nContent-Disposition: form-data; name=\"session_id\"\r\n\r\na\r\n\
                          --x\r\nContent-Disposition: form-data; name=\"logical_action_step\"\r\n\r\n0\r\n\
                          --x\r\nContent-Disposition: form-data; name=\"image\"; filename=\"a.jpg\"\r\n\r\n1\r\n--x--\r\n";
    for (request, expected) in [
        (
            post_request(
                "/cot/piperx/tcp/push_history_frame",
                type_multipart,
                sparse_history,
            ),
            StatusCode::BAD_REQUEST,
        ),
        (
            post_request(prefix, "application/json", "{}"),
            StatusCode::BAD_REQUEST,
        ),
        (
            post_request(prefix, type_urlencoded, "session_id=x&session_id=y"),
            StatusCode::BAD_REQUEST,
        ),
        (
            post_request(
                &format!("{prefix}?cot=on&enable_cot=off"),
                type_urlencoded,
                "session_id=x",
            ),
            StatusCode::BAD_REQUEST,
        ),
        (
            post_request(prefix, type_urlencoded, oversized),
            StatusCode::PAYLOAD_TOO_LARGE,
        ),
        (
            post_request(prefix, type_urlencoded, too_many_fields),
            StatusCode::PAYLOAD_TOO_LARGE,
        ),
        (
            post_request(prefix, type_multipart, big_part),
            StatusCode::PAYLOAD_TOO_LARGE,
        ),
        (
            post_request(
                "/no_cot/piperx/tcp/start_episode",
                type_urlencoded,
                "session_id=x",
            ),
            StatusCode::SERVICE_UNAVAILABLE,
        ),
    ] {
        assert_eq!(send(&flash, request).await.0, expected);
    }
    assert!(queue.try_recv().is_err());
    assert_eq!(state.body_permits.available_permits(), 8);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn episode_fifo_preserves_scope_and_uploaded_filenames() {
    use super::super::{WorkReply, Worker};
    let (first, first_queue) = Worker::channel();
    let (second, second_queue) = Worker::channel();
    let state = flash_state(vec![first, second]);
    let flash = super::super::router(state.clone());
    let launch = |request| {
        let app = flash.clone();
        tokio::spawn(async move { send(&app, request).await })
    };
    let type_urlencoded = "application/x-www-form-urlencoded";
    let type_multipart = "multipart/form-data; boundary=x";
    let form_start = || "session_id=abc%2B01";
    let start = launch(post_request(
        "/no_cot/franka/start_episode",
        type_urlencoded,
        form_start(),
    ));
    let started = first_queue
        .recv_timeout(std::time::Duration::from_secs(3))
        .unwrap();
    let cot_start = launch(post_request(
        "/cot/franka/tcp/start_episode",
        type_urlencoded,
        form_start(),
    ));
    let cot_started = second_queue
        .recv_timeout(std::time::Duration::from_secs(3))
        .unwrap();
    let push = launch(post_request(
        "/no_cot/franka/tcp/push_history_frame",
        type_multipart,
        "--x\r\nContent-Disposition: form-data; name=\"session_id\"\r\n\r\nabc+01\r\n\
         --x\r\nContent-Disposition: form-data; name=\"logical_action_step\"\r\n\r\n12\r\n\
         --x\r\nContent-Disposition: form-data; name=\"image\"; filename=\"history_main.jpg\"\r\n\r\nabc\r\n--x--\r\n",
    ));
    let pushed = first_queue
        .recv_timeout(std::time::Duration::from_secs(3))
        .unwrap();
    let end = launch(post_request(
        "/no_cot/franka/eef/end_episode",
        type_urlencoded,
        form_start(),
    ));
    let ended = first_queue
        .recv_timeout(std::time::Duration::from_secs(3))
        .unwrap();
    for (work, expected_mode, expected_control) in [
        (&started, Mode::NoCot, Control::Joint),
        (&cot_started, Mode::Cot, Control::Tcp),
        (&pushed, Mode::NoCot, Control::Tcp),
        (&ended, Mode::NoCot, Control::Eef),
    ] {
        let Operation::Dm1Flash(request) = &work.operation else {
            panic!()
        };
        assert_eq!(request.route.mode, expected_mode);
        assert_eq!(request.route.control, expected_control);
        assert_eq!(request.session_id.as_deref(), Some("abc+01"));
    }
    let Operation::Dm1Flash(request) = &pushed.operation else {
        panic!()
    };
    let dm1_wire::RequestBody::Push(frame) = &request.operation else {
        panic!()
    };
    assert_eq!(frame.step, 12);
    assert_eq!(frame.images, vec![None, Some(b"abc".to_vec()), None]);
    for work in [started, cot_started, pushed, ended] {
        work.completion
            .finish(Ok(WorkReply::Dm1Flash(json!({"ok": true}))));
    }
    for response in [start, cot_start, push, end] {
        assert_eq!(
            response.await.unwrap(),
            (StatusCode::OK, json!({"ok": true}))
        );
    }
    let routing = state.routing.lock().unwrap();
    assert!(routing.sessions.contains_key("cot:franka:abc+01"));
    assert!(!routing.sessions.contains_key("no_cot:franka:abc+01"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stalled_flash_upload_releases_body_permit() {
    use std::io::{BufRead, BufReader};
    use std::time::Duration;
    let (worker, queue) = super::super::Worker::channel();
    let mut state = flash_state(vec![worker]);
    Arc::get_mut(&mut state).unwrap().body_timeout = Some(Duration::from_millis(50));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let app = super::super::router(state.clone());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let stream = partial_upload(
        address,
        "/no_cot/piperx/tcp/start_episode",
        "application/x-www-form-urlencoded",
        "session_id=ab",
    );
    let mut status = String::new();
    BufReader::new(stream).read_line(&mut status).unwrap();
    assert!(status.starts_with("HTTP/1.1 408 "), "{status}");
    assert_eq!(state.body_permits.available_permits(), 8);
    assert!(queue.try_recv().is_err());
    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn process_frame_dispatches_observation_and_returns_legacy_response() {
    use super::super::{WorkReply, Worker};
    use std::time::Duration;
    let (worker, queue) = Worker::channel();
    let flash = super::super::router(flash_state(vec![worker]));
    let mut body = String::new();
    for (name, value) in [
        ("text", "pick up the blue block"),
        ("states", "[0,0,0,0,0,0]"),
        ("state_space", "joint"),
        ("enable_cot", "false"),
    ] {
        body.push_str(&format!(
            "--x\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
        ));
    }
    for index in 0..4 {
        body.push_str(&format!(
            "--x\r\nContent-Disposition: form-data; name=\"image\"; filename=\"image_{index}.jpg\"\r\n\r\n{index}\r\n"
        ));
    }
    body.push_str("--x--\r\n");
    let request = post_request(
        "/no_cot/nexarm/tcp/front_first/process_frame",
        "multipart/form-data; boundary=x",
        body,
    );
    let response = tokio::spawn(async move { send(&flash, request).await });
    let work = queue.recv_timeout(Duration::from_secs(3)).unwrap();
    let Operation::Dm1Flash(request) = work.operation else {
        panic!("wrong queued operation");
    };
    let dm1_wire::RequestBody::Infer(obs) = request.operation else {
        panic!("expected inference");
    };
    assert_eq!(request.route.control, Control::Tcp);
    assert_eq!(request.route.mode, Mode::NoCot);
    assert_eq!(request.route.robot, Robot::Nexarm);
    assert_eq!(obs.state.values, [0.; 6]);
    assert_eq!(obs.instruction, "pick up the blue block");
    assert_eq!(
        obs.images,
        [b'1', b'2', b'0', b'3'].map(|id| Some(vec![id]))
    );

    let actions = json!(vec![[0.; 7]; 50]);
    work.completion.finish(Ok(WorkReply::Dm1Flash(json!({
        "response": actions,
        "robot": "nexarm",
        "enable_cot": false,
        "output": "tcp",
        "timings": {"total_ms": 2},
    }))));
    let (code, result) = response.await.unwrap();
    assert_eq!(code, StatusCode::OK);
    assert_eq!(result["response"], actions);
    assert_eq!(result["output"], "tcp");
    assert!(result["timings"]["server_ms"].as_f64().unwrap() >= 0.);
}

#[tokio::test]
async fn both_short_paths_share_the_same_body_handler() {
    let (worker, queue) = super::super::Worker::channel();
    let router = super::super::router(flash_state(vec![worker]));
    let handler = std::thread::spawn(move || {
        for _ in 0..2 {
            let work = queue
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap();
            let Operation::Dm1Flash(input) = &work.operation else {
                panic!()
            };
            assert_eq!(input.route.robot, Robot::Piperx);
            assert_eq!(input.route.control, Control::Tcp);
            assert_eq!(input.session_id.as_deref(), Some("episode"));
            work.completion.finish(Ok(WorkReply::Dm1Flash(
                json!({"response":[[1.0]],"timings":{}}),
            )));
        }
    });
    let body = json!({"mode":"no_cot","robot_type":"piperx","output":"tcp","state_space":"joint",
        "text":"pick","states":vec![0;14],"images":["eA==","eQ==","eg=="],
        "session_id":"episode","current_action_step":30});
    for path in ["/v1/infer", "/process_frame"] {
        let (status, result) = send(
            &router,
            post_request(path, "application/json", body.to_string()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(result["actions"], json!([[1.0]]));
        assert_eq!(result["actions"], result["response"]);
        assert_eq!(
            send(&router, post_request(path, "application/json", "{"))
                .await
                .0,
            StatusCode::BAD_REQUEST
        );
    }
    handler.join().unwrap();
}
