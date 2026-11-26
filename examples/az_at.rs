// Uhol (°) bodov záberu 3840x2160: az_at <dewarp.json> x,y [x,y ...]
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let p = object_detect::dewarp::DewarpParams::load(&a[0]).unwrap();
    for s in &a[1..] {
        let v: Vec<f64> = s.split(',').map(|x| x.parse().unwrap()).collect();
        println!("{s} -> {:.1}", p.azimuth_deg(v[0], v[1]));
    }
}
