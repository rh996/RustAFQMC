pub mod operator;
pub mod udv;
pub mod wavefunction;
pub mod lattice;

pub use operator::{Operator, OperatorType};
pub use udv::{UdvState, UdvSide};
pub use wavefunction::WaveFunction;
pub use lattice::Lattice;

use faer::Mat;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct Configuration {
    pub f: Mat<f64>, // [n_op, ltrot]
}

impl Configuration {
    pub fn new(n_op: usize, ltrot: usize) -> Self {
        Self {
            f: Mat::zeros(n_op, ltrot),
        }
    }
}
