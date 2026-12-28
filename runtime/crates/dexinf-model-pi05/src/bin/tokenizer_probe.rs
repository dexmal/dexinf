use dexinf_model_pi05::tokenizer::Tokenizer;
use std::{fs, path::Path};
fn run() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 {
        return Err("usage: tokenizer-probe model prompts.json".into());
    }
    let prompts: Vec<String> =
        serde_json::from_slice(&fs::read(&args[2]).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let mut tokenizer = Tokenizer::load(Path::new(&args[1]))?;
    for (index, prompt) in prompts.iter().enumerate() {
        let (tokens, mask) = tokenizer.encode(prompt)?;
        println!(
            "{}",
            serde_json::json!({"case":index,"tokens":tokens.as_slice(),"mask":mask.as_slice()})
        );
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
