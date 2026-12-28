//! The same target declarations and expected decisions are consumed by Python.
//! This tests target admission only; artifact proofs remain separate checks.
use super::*;

#[test]
fn target_declarations_match_the_shared_python_contract_cases() {
    let fixture: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../tests/fixtures/target_identity_contract.json"
    )))
    .unwrap();
    assert_eq!(fixture["schema_version"], 1);
    let cases = fixture["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let family = case["family"].as_str().unwrap();
        let bundle = Bundle {
            root: "/not-used-by-target-admission".into(),
            manifest: serde_json::json!({"family":family,"target":case["target"]}),
            sha256: "not-used".into(),
            files: Default::default(),
            candidate: true,
        };
        let result = match family {
            "dm05" => dm05::contract::validate_target(&bundle),
            "pi05" => pi05::contract::validate_target(&bundle),
            other => panic!("unsupported fixture family: {other}"),
        };
        assert_eq!(
            result.is_ok(),
            case["accepted"].as_bool().unwrap(),
            "{}: {result:?}",
            case["name"]
        );
    }
}
