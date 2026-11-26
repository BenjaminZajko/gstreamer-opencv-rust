fn main() -> object_detect::Result<()> {
    let m = opencv::core::Mat::new_rows_cols_with_default(70, 140, opencv::core::CV_8UC1, opencv::core::Scalar::all(128.0))?;
    let mut o = object_detect::plates::PlateOcr::new("models/plates/european_mobile_vit_v2_ocr.onnx")?;
    println!("ocr ok: {:?}", o.read(&m).map(|r| r.text));
    let c = opencv::core::Mat::new_rows_cols_with_default(300, 500, opencv::core::CV_8UC3, opencv::core::Scalar::all(128.0))?;
    let mut d = object_detect::plates::PlateDetector::new("models/plates/yolo-v9-t-640-license-plates-end2end.onnx")?;
    println!("det ok: {:?}", d.detect(&c, 0.1).map(|v| v.len()));
    Ok(())
}
