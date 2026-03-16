use faer::Mat;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaveFunction {
    pub p: Mat<Complex64>,
    pub degen: f64,
}

impl WaveFunction {
    pub fn new(ndim: usize, n_part: usize) -> Self {
        Self {
            p: Mat::zeros(ndim, n_part),
            degen: 0.0,
        }
    }
}
