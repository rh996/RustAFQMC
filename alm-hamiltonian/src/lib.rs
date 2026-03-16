use alm_algebra::{Operator, UdvState, Configuration};
use faer::Mat;
use num_complex::Complex64;

pub mod hubbard;
pub mod tv;
pub mod kondo;
pub mod lrc;
pub mod z2_matter;

pub use hubbard::Hubbard;
pub use tv::TV;
pub use kondo::Kondo;
pub use lrc::LRC;
pub use z2_matter::Z2Matter;

pub trait Hamiltonian {
    fn init(&mut self);
    
    /// Returns the interaction operators for each flavor.
    fn op_v(&self) -> &[Vec<Operator>];
    
    /// Returns the hopping operators for each flavor.
    fn op_t(&self) -> &[Vec<Operator>];
    
    /// Bosonic part of the action ratio.
    fn s0(&self, n: usize, nt: usize, hs_new: Complex64, config: &Configuration) -> f64;
    
    /// Equal-time observables.
    fn obser(&mut self, gr: &[Mat<Complex64>], phase: Complex64, ntau: usize, weight: f64);
    
    /// Time-displaced observables.
    fn obsert(&mut self, nt: usize, gt0: &[Mat<Complex64>], g0t: &[Mat<Complex64>], g00: &[Mat<Complex64>], gtt: &[Mat<Complex64>], phase: Complex64, weight: f64);
    
    /// Reconstruction of non-calculated flavor blocks for the weight.
    fn weight_reconstruction(&self, weight: &mut [Complex64]);
    
    /// Reconstruction of non-calculated flavor blocks for the Green function.
    fn gr_reconstruction(&self, gr: &mut Mat<Complex64>);
}
