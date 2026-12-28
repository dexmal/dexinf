use super::*;

fn request(session: Option<&str>, time: f64) -> InferenceRequest {
    InferenceRequest {
        schema_version: 1,
        instruction: "Pick up the green block.".into(),
        images: Default::default(),
        state: vec![0.0; 14],
        session_id: session.map(str::to_owned),
        obs_timestamp_s: Some(time),
        control_step: None,
        history_images: None,
        enable_cot: None,
        seed: None,
        request_id: None,
        expected_bundle_sha256: None,
    }
}

#[test]
fn sampling_follows_first_successful_observation_and_retains_actual_ages() {
    let mut history = History::default();
    let mut dst = Vec::new();
    let mut frame = vec![0; RGB_BYTES];

    for (time, marker) in [(10.0, 1), (10.5, 2), (11.2, 3), (11.8, 4), (13.7, 5)] {
        let req = request(Some("episode"), time);
        let (now, _) = history.read(&req, None, &mut dst).unwrap();
        frame.fill(marker);
        history.commit(&req, now, &frame, vec![]);
    }
    frame.fill(255);
    let (_, ages) = history
        .read(&request(Some("episode"), 14.0), None, &mut dst)
        .unwrap();
    assert_eq!(ages, [4.0, 14.0 - 11.2, 14.0 - 13.7]);
    assert_eq!(dst.len(), 3 * RGB_BYTES);
    for (triad, marker) in dst.chunks_exact(RGB_BYTES).zip([1, 3, 5]) {
        assert!(triad.iter().all(|&value| value == marker));
    }

    let (_, ages) = history
        .read(&request(Some("episode"), 26.0), None, &mut dst)
        .unwrap();
    assert_eq!(ages.first(), Some(&16.0));
    let (_, ages) = history
        .read(&request(Some("episode"), 26.5), None, &mut dst)
        .unwrap();
    assert_eq!(ages, [26.5 - 11.2, 26.5 - 13.7]);
    assert_eq!(dst[0], 3);

    // A repeated timestamp excludes the current frame, even if it was sampled.
    let (_, ages) = history
        .read(&request(Some("episode"), 13.7), None, &mut dst)
        .unwrap();
    assert_eq!(ages, [13.7 - 10.0, 13.7 - 11.2]);
}

#[test]
fn explicit_history_preserves_bytes_and_still_checks_episode_time() {
    let mut history = History::default();
    let mut req = request(Some("episode"), 2.0);
    req.control_step = Some(300);
    let mut frames = vec![9; 2 * RGB_BYTES];
    let (now, ages) = history.read(&req, Some(2), &mut frames).unwrap();
    assert_eq!(now, 2.0);
    assert_eq!(ages, [2.0, 1.0]);
    assert!(frames.iter().all(|&byte| byte == 9));
    history.commit(&req, now, &frames[..RGB_BYTES], vec![]);

    req.obs_timestamp_s = Some(1.0);
    assert!(history.read(&req, Some(2), &mut frames).is_err());
    req.obs_timestamp_s = None;
    assert_eq!(history.read(&req, Some(2), &mut frames).unwrap().0, 10.0);

    req.obs_timestamp_s = Some(f64::INFINITY);
    assert!(history.read(&req, Some(2), &mut frames).is_err());
    history.reset(Some("episode"));
    req.obs_timestamp_s = Some(1.0);
    frames.clear();
    assert!(
        history
            .read(&req, Some(0), &mut frames)
            .unwrap()
            .1
            .is_empty()
    );
}

#[test]
fn successful_calls_refresh_the_lru_and_anonymous_calls_never_cache() {
    let mut history = History::default();
    let mut dst = Vec::new();
    let frame = vec![0; RGB_BYTES];
    let first = request(Some("0"), 1.0);
    let second = request(Some("1"), 2.0);
    for i in 0..MAX_SESSIONS {
        let tokens = if i == 1 {
            vec![456, DRAFT_STOP]
        } else {
            vec![]
        };
        history.commit(&request(Some(&i.to_string()), 1.0), 1.0, &frame, tokens);
    }
    history.commit(&first, 1.0, &frame, vec![123, DRAFT_STOP]);
    // A read alone must not extend the lifetime of an episode.
    history.read(&second, None, &mut dst).unwrap();
    history.commit(&request(Some("new"), 1.0), 1.0, &frame, vec![]);
    assert!(history.read(&second, None, &mut dst).unwrap().1.is_empty());
    assert!(history.draft(&second).is_empty());
    assert_eq!(history.draft(&first), [123, DRAFT_STOP]);
    assert_eq!(
        history
            .read(&request(Some("0"), 2.0), None, &mut dst)
            .unwrap()
            .1,
        [1.0]
    );

    let anonymous = request(None, 0.0);
    history.commit(&anonymous, 0.0, &frame, vec![456, DRAFT_STOP]);
    assert!(history.draft(&anonymous).is_empty());
    assert!(
        history
            .read(&anonymous, None, &mut dst)
            .unwrap()
            .1
            .is_empty()
    );
    assert!(dst.is_empty());
}

#[test]
fn drafts_are_keyed_by_session_and_instruction_and_clear_independently() {
    let mut history = History::default();
    let frame = vec![0; RGB_BYTES];
    let first = request(Some("episode"), 1.0);
    let mut other_prompt = first.clone();
    other_prompt.instruction = "Put the block down.".into();
    let other_session = request(Some("other"), 1.0);
    history.commit(&first, 1.0, &frame, vec![1, DRAFT_STOP]);
    history.commit(&other_prompt, 1.0, &frame, vec![2, DRAFT_STOP]);
    history.commit(&other_session, 1.0, &frame, vec![3, DRAFT_STOP]);
    history.commit(&first, 1.0, &frame, vec![4, 5, DRAFT_STOP]);
    let expected = [4, 5, DRAFT_STOP, 1, DRAFT_STOP];
    assert_eq!(history.draft(&first), expected);
    assert_eq!(history.draft(&other_prompt), [2, DRAFT_STOP]);

    history.clear_draft(None);
    assert_eq!(history.draft(&first), expected);
    history.clear_draft(Some("episode"));
    assert!(history.draft(&first).is_empty());
    assert!(history.draft(&other_prompt).is_empty());
    assert_eq!(history.draft(&other_session), [3, DRAFT_STOP]);
    let (_, ages) = history
        .read(&request(Some("episode"), 2.0), None, &mut Vec::new())
        .unwrap();
    assert_eq!(ages, [1.0]);

    history.reset(None);
    assert!(history.draft(&other_session).is_empty());
    assert!(
        history
            .read(&request(Some("other"), 2.0), None, &mut Vec::new())
            .unwrap()
            .1
            .is_empty()
    );
    assert!(history.sessions.is_empty());
}

#[test]
fn draft_abi_keeps_six_complete_trajectories_within_its_token_budget() {
    let mut history = History::default();
    let frame = vec![0; RGB_BYTES];
    let req = request(Some("episode"), 1.0);

    for token in 1..=8 {
        history.commit(&req, 1.0, &frame, vec![token, DRAFT_STOP]);
    }
    let expected: Vec<_> = (3..=8)
        .rev()
        .flat_map(|token| [token, DRAFT_STOP])
        .collect();
    assert_eq!(history.draft(&req), expected);

    let mut latest = vec![9; MAX_DRAFT_TOKENS - 3];
    latest.push(DRAFT_STOP);
    history.commit(&req, 1.0, &frame, latest.clone());
    latest.extend([8, DRAFT_STOP]);
    assert_eq!(history.draft(&req), latest);
    assert_eq!(latest.len(), MAX_DRAFT_TOKENS);

    history.commit(&req, 1.0, &frame, vec![10]);
    assert_eq!(history.draft(&req), latest);
    history.commit(&req, 1.0, &frame, vec![11, DRAFT_STOP, 12]);
    let mut expected = vec![11, DRAFT_STOP];
    expected.extend_from_slice(&latest[..MAX_DRAFT_TOKENS - 2]);
    assert_eq!(history.draft(&req), expected);
}
