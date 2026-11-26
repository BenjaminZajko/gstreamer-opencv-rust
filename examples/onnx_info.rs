//! Vypíše vstupy a výstupy ONNX modelu: cargo run --release --example onnx_info -- model.onnx
fn main() -> object_detect::Result<()> {
    let p = std::env::args().nth(1).ok_or("cesta k modelu")?;
    let s = ort::session::Session::builder(object_detect::yolox::ort_env()?).map_err(|e| e.to_string())?.commit_from_file(&p).map_err(|e| e.to_string())?;
    for i in s.inputs() { println!("vstup  {} {:?}", i.name(), i.dtype()); }
    for o in s.outputs() { println!("výstup {} {:?}", o.name(), o.dtype()); }
    Ok(())
}
