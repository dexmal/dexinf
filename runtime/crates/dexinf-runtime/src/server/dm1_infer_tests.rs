use super::*;
use crate::dm1_wire::{Control, RequestBody, Robot};
use crate::server::{Worker, tests::flash_state};
use axum::body::{Body, to_bytes};

fn multipart(history: usize) -> Request {
    let mut body = String::new();
    for (name, line) in [
        ("text", "Pick up the cup."),
        ("states", "[0,0,0,0,0,0,0,0,0,0,0,0,0,0]"),
    ] {
        body.push_str(&format!(
            "--infer-test\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{line}\r\n"
        ));
    }
    for name in std::iter::repeat_n("image", 3).chain(std::iter::repeat_n("history_image", history))
    {
        body.push_str(&format!("--infer-test\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"image.jpg\"\r\n\r\nx\r\n"));
    }
    body.push_str("--infer-test--\r\n");
    Request::post("/v1/infer?robot=dos_w1&control=joint")
        .header("content-type", "multipart/form-data; boundary=infer-test")
        .header(REQUEST_ID, "test-id")
        .body(Body::from(body))
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn standalone_accepts_query_and_returns_legacy_schema() {
    let (worker, queue) = Worker::with_capacity(2);
    let state = flash_state(vec![worker]);
    let task = tokio::spawn(infer(State(state), multipart(0)));
    let work = queue.recv_timeout(Duration::from_secs(1)).unwrap();
    let Operation::Dm1Query(input, _) = &work.operation else {
        panic!("expected query inference")
    };
    assert_eq!(input.route.robot, Robot::Dosw1);
    assert_eq!(input.route.control, Control::Joint);
    let body = json!({"actions": [[1.0]], "metadata": {"latency_ms": 1.0}, "input_tokens": 1, "output_tokens": 0});
    work.completion
        .finish(Ok(WorkReply::Dm1Flash(body.clone())));
    let response = task.await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[REQUEST_ID], "test-id");
    let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
    assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), body);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn standalone_selects_available_worker() {
    let (first, _first_queue) = Worker::with_capacity(1);
    let held = first.capacity.clone().try_acquire_owned().unwrap();
    let (second, second_queue) = Worker::with_capacity(1);
    let state = flash_state(vec![first, second]);
    let task = tokio::spawn(infer(State(state), multipart(0)));
    let work = second_queue.recv_timeout(Duration::from_secs(1)).unwrap();
    work.completion
        .finish(Ok(WorkReply::Dm1Flash(json!({"actions": [[1.0]]}))));
    assert_eq!(task.await.unwrap().status(), StatusCode::OK);
    drop(held);
}

fn json_request(value: Value) -> Request {
    Request::post("/v1/infer")
        .header("content-type", "application/json; charset=utf-8")
        .body(Body::from(value.to_string()))
        .unwrap()
}

fn flat() -> Value {
    json!({"text":"pick up the block", "states":vec![0;14], "images":["eA==","eQ==","eg=="]})
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn standalone_json_body_and_opendm_use_existing_flash_dispatch() {
    let (worker, queue) = Worker::with_capacity(1);
    let state = flash_state(vec![worker]);
    let nested = json!({"observation":{"prompt":"pick up the block","state":vec![0;14],
        "images":{"2":"eQ==","3":"eg==","1":"data:image/png;base64,eA=="},
        "control_mode":"tcp","robot_type":"piperx"},"sampling":{"num_steps":10,"seed":123}});
    for (body, seed) in [(flat(), None), (nested, Some(123))] {
        let task = tokio::spawn(infer(State(state.clone()), json_request(body)));
        let work = queue.recv_timeout(Duration::from_secs(2)).unwrap();
        let Operation::Dm1Flash(input) = &work.operation else {
            panic!("expected native flash dispatch")
        };
        assert_eq!(
            input.route,
            Route::parse("no_cot", "piperx", Some("tcp"), "process_frame").unwrap()
        );
        let RequestBody::Infer(obs) = &input.operation else {
            panic!()
        };
        assert_eq!(obs.seed, seed);
        assert_eq!(obs.instruction, "pick up the block");
        assert_eq!(
            obs.images,
            vec![Some(vec![120]), Some(vec![121]), Some(vec![122])]
        );
        work.completion.finish(Ok(WorkReply::Dm1Flash(json!({"response":[[1.]],"timings":{"total_ms":2.,"prompt_tokens":12,"generated_tokens":0}}))));
        let response = task.await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let data: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(data["actions"], json!([[1.]]));
        assert_eq!(data["response"], data["actions"]);
        assert_eq!(data["model_latency_ms"], 2.);
        assert!(data["metadata"]["latency_ms"].is_number());
    }
}

#[tokio::test]
async fn multipart_body_scope_and_rejections() {
    let (worker, queue) = Worker::with_capacity(1);
    let state = flash_state(vec![worker]);
    let (mut parts, body) = multipart(0).into_parts();
    parts.uri = "/v1/infer".parse().unwrap();
    let body = String::from_utf8(to_bytes(body, 4096).await.unwrap().to_vec()).unwrap();
    let mut prefix = String::new();
    for (name, value) in [
        ("mode", "cot"),
        ("robot_type", "aloha"),
        ("output", "joint"),
    ] {
        prefix.push_str(&format!(
            "--infer-test\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
        ));
    }
    let req = Request::from_parts(
        parts,
        Body::from(prefix + &body.replace("name=\"image\"", "name=\"images\"")),
    );
    let input = super::super::dm1_body::read(req, &state, None)
        .await
        .unwrap();
    assert_eq!(
        input.route,
        Route::parse("cot", "aloha", Some("joint"), "process_frame").unwrap()
    );
    for (name, value) in [
        ("images", json!(["!!"])),
        ("mode", json!("bogus")),
        ("robot_type", json!("bad")),
        ("images", json!({"2":"eA=="})),
        ("output", json!("bad")),
        ("text", json!([])),
        ("states", json!([])),
        ("sampling", json!({"num_steps":12})),
    ] {
        let mut body = flat();
        body[name] = value;
        assert_eq!(
            infer(State(state.clone()), json_request(body))
                .await
                .status(),
            StatusCode::BAD_REQUEST
        );
    }
    let mut conflict = flat();
    conflict["output"] = json!("joint");
    let mut req = json_request(conflict);
    *req.uri_mut() = "/v1/infer?robot=piperx&control=tcp".parse().unwrap();
    assert_eq!(
        infer(State(state), req).await.status(),
        StatusCode::BAD_REQUEST
    );
    assert!(queue.try_recv().is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn inline_history_excludes_session_id() {
    let (worker, queue) = Worker::with_capacity(1);
    let state = flash_state(vec![worker]);
    let mut body = flat();
    body["history_images"] = json!(["eA==", "eQ==", "eg=="]);
    let task = tokio::spawn(infer(State(state.clone()), json_request(body)));
    let work = queue.recv_timeout(Duration::from_secs(2)).unwrap();
    let Operation::Dm1Flash(input) = &work.operation else {
        panic!()
    };
    let RequestBody::Infer(obs) = &input.operation else {
        panic!()
    };
    assert_eq!(obs.inline_history.len(), 1);
    work.completion
        .finish(Ok(WorkReply::Dm1Flash(json!({"actions":[[0.]]}))));
    assert_eq!(task.await.unwrap().status(), StatusCode::OK);
    let mut body = flat();
    body["history_images"] = json!(["eA==", "eQ==", "eg=="]);
    body["session_id"] = json!("test");
    assert_eq!(
        infer(State(state), json_request(body)).await.status(),
        StatusCode::BAD_REQUEST
    );
}

#[tokio::test]
async fn full_query_queue_rejects_before_reading_and_echoes_id() {
    let (worker, queue) = Worker::with_capacity(1);
    let _held = worker.reserve().unwrap();
    let state = flash_state(vec![worker]);
    let mut request = multipart(0);
    *request.body_mut() = Body::empty();
    let response = infer(State(state), request).await;
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers()[REQUEST_ID], "test-id");
    assert!(queue.try_recv().is_err());
}

#[test]
fn query_actions_must_have_the_native_shape_and_finite_numbers() {
    let expected = [1, 2];
    assert!(validate_actions(&json!({"response":[[0., 1.]]}), expected).is_ok());
    for actions in [
        json!([]),
        json!([[1.]]),
        json!([[1., null]]),
        json!([[1., "0"]]),
    ] {
        assert!(validate_actions(&json!({"response":actions}), expected).is_err());
    }
}
