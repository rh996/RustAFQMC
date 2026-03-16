use alm_algebra::{Operator, OperatorType, Lattice};
use crate::Hamiltonian;
use faer::Mat;
use num_complex::Complex64;

pub struct TV {
    pub lattice: Lattice,
    pub n_sites: usize,
    pub t: f64,
    pub v: f64,
    pub beta: f64,
    pub dtau: f64,
    pub ltrot: usize,
    pub op_v: Vec<Vec<Operator>>,
    pub op_t: Vec<Vec<Operator>>,
}

impl TV {
    pub fn new(lx: usize, ly: usize, t: f64, v: f64, beta: f64, dtau: f64) -> Self {
        let n_sites = lx * ly;
        let ltrot = (beta / dtau).round() as usize;
        let lattice = Lattice::new_square(lx, ly);
        
        let mut model = Self {
            lattice,
            n_sites,
            t,
            v,
            beta,
            dtau,
            ltrot,
            op_v: vec![Vec::new(); 1], // N_FL = 1 for t-V SU(N)
            op_t: vec![Vec::new(); 1],
        };
        
        model.init();
        model
    }
}

impl Hamiltonian for TV {
    fn init(&mut self) {
        let lx = (self.n_sites as f64).sqrt() as usize;
        let ly = lx;
        
        // 1. Hopping operators (SU(N) color independent)
        let mut ops_t = Vec::new();
        for y in 0..ly {
            for x in 0..lx {
                let i = y * lx + x;
                let ix = y * lx + (x + 1) % lx;
                let mut op = Operator::new(2, OperatorType::Ising);
                op.p = vec![i, ix];
                op.o.write(0, 1, Complex64::new(-self.dtau * self.t, 0.0));
                op.o.write(1, 0, Complex64::new(-self.dtau * self.t, 0.0));
                op.set();
                op.g = Complex64::new(1.0, 0.0);
                ops_t.push(op);
                
                let iy = ((y + 1) % ly) * lx + x;
                let mut op = Operator::new(2, OperatorType::Ising);
                op.p = vec![i, iy];
                op.o.write(0, 1, Complex64::new(-self.dtau * self.t, 0.0));
                op.o.write(1, 0, Complex64::new(-self.dtau * self.t, 0.0));
                op.set();
                op.g = Complex64::new(1.0, 0.0);
                ops_t.push(op);
            }
        }
        self.op_t[0] = ops_t;

        // 2. Interaction operators (decoupled on bonds)
        // V (n_i - 1/2)(n_j - 1/2) = -V/2 (c_i^dag c_j + c_j^dag c_i)^2 + constant
        // Decoupling: exp(dtau * V/2 * (c_i^dag c_j + c_j^dag c_i)^2)
        // Let A = (c_i^dag c_j + c_j^dag c_i). We use exp(dtau * V/2 * A^2)
        
        let mut ops_v = Vec::new();
        let g_v = (self.dtau * self.v / 2.0).sqrt();
        for y in 0..ly {
            for x in 0..lx {
                let i = y * lx + x;
                // Horizontal bond
                let ix = y * lx + (x + 1) % lx;
                let mut op = Operator::new(2, OperatorType::DiscreteHS);
                op.p = vec![i, ix];
                op.o.write(0, 1, Complex64::new(1.0, 0.0));
                op.o.write(1, 0, Complex64::new(1.0, 0.0));
                op.set();
                op.g = Complex64::new(g_v, 0.0);
                ops_v.push(op);

                // Vertical bond
                let iy = ((y + 1) % ly) * lx + x;
                let mut op = Operator::new(2, OperatorType::DiscreteHS);
                op.p = vec![i, iy];
                op.o.write(0, 1, Complex64::new(1.0, 0.0));
                op.o.write(1, 0, Complex64::new(1.0, 0.0));
                op.set();
                op.g = Complex64::new(g_v, 0.0);
                ops_v.push(op);
            }
        }
        self.op_v[0] = ops_v;
    }

    fn op_v(&self) -> &[Vec<Operator>] {
        &self.op_v
    }

    fn op_t(&self) -> &[Vec<Operator>] {
        &self.op_t
    }

    fn s0(&self, _n: usize, _nt: usize, _hs_new: Complex64, _config: &alm_algebra::Configuration) -> f64 {
        1.0
    }

    fn obser(&mut self, _gr: &[Mat<Complex64>], _phase: Complex64, _ntau: usize, _weight: f64) {
        // TODO
    }

    fn obsert(&mut self, _nt: usize, _gt0: &[Mat<Complex64>], _g0t: &[Mat<Complex64>], _g00: &[Mat<Complex64>], _gtt: &[Mat<Complex64>], _phase: Complex64, _weight: f64) {
        // TODO
    }

    fn weight_reconstruction(&self, _weight: &mut [Complex64]) {
    }

    fn gr_reconstruction(&self, _gr: &mut Mat<Complex64>) {
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tv_init() {
        let lx = 4;
        let ly = 4;
        let t = 1.0;
        let v = 2.0;
        let beta = 5.0;
        let dtau = 0.1;
        let tv = TV::new(lx, ly, t, v, beta, dtau);
        assert_eq!(tv.n_sites, 16);
        assert_eq!(tv.ltrot, 50);
        assert_eq!(tv.op_v[0].len(), 32); // 16 sites * 2 bonds each
        assert_eq!(tv.op_t[0].len(), 32);
    }
}
