use alm_algebra::{Operator, OperatorType, Lattice};
use crate::Hamiltonian;
use faer::Mat;
use num_complex::Complex64;

pub struct Kondo {
    pub lattice: Lattice,
    pub n_sites: usize, // number of unit cells
    pub t: f64,
    pub jk: f64,
    pub uc: f64,
    pub uf: f64,
    pub beta: f64,
    pub dtau: f64,
    pub ltrot: usize,
    pub op_v: Vec<Vec<Operator>>,
    pub op_t: Vec<Vec<Operator>>,
}

impl Kondo {
    pub fn new(lx: usize, ly: usize, t: f64, jk: f64, uc: f64, uf: f64, beta: f64, dtau: f64) -> Self {
        let n_sites = lx * ly;
        let ltrot = (beta / dtau).round() as usize;
        let lattice = Lattice::new_square(lx, ly);
        
        let mut model = Self {
            lattice,
            n_sites,
            t,
            jk,
            uc,
            uf,
            beta,
            dtau,
            ltrot,
            op_v: vec![Vec::new(); 1], // N_FL = 1
            op_t: vec![Vec::new(); 1],
        };
        
        model.init();
        model
    }
}

impl Hamiltonian for Kondo {
    fn init(&mut self) {
        let lx = (self.n_sites as f64).sqrt() as usize;
        let ly = lx;
        let n_dim = self.n_sites * 2; // c and f orbitals per unit cell
        
        // 1. Hopping operators (only for c-electrons)
        let mut ops_t = Vec::new();
        for y in 0..ly {
            for x in 0..lx {
                let i_c = (y * lx + x) * 2; // orbital 0 is c
                let ix_c = (y * lx + (x + 1) % lx) * 2;
                let mut op = Operator::new(2, OperatorType::Ising);
                op.p = vec![i_c, ix_c];
                op.o.write(0, 1, Complex64::new(-self.dtau * self.t, 0.0));
                op.o.write(1, 0, Complex64::new(-self.dtau * self.t, 0.0));
                op.set();
                op.g = Complex64::new(1.0, 0.0);
                ops_t.push(op);
                
                let iy_c = (((y + 1) % ly) * lx + x) * 2;
                let mut op = Operator::new(2, OperatorType::Ising);
                op.p = vec![i_c, iy_c];
                op.o.write(0, 1, Complex64::new(-self.dtau * self.t, 0.0));
                op.o.write(1, 0, Complex64::new(-self.dtau * self.t, 0.0));
                op.set();
                op.g = Complex64::new(1.0, 0.0);
                ops_t.push(op);
            }
        }
        self.op_t[0] = ops_t;

        // 2. Interaction operators
        let mut ops_v = Vec::new();
        
        // Kondo coupling J_K sum_i S_i^c . S_i^f
        // Decoupled as bond interaction -J_K/2 (c_i^dag f_i + f_i^dag c_i)^2
        let g_jk = (self.dtau * self.jk / 4.0).sqrt(); // Assuming N_SUN=2
        for i in 0..self.n_sites {
            let i_c = i * 2;
            let i_f = i * 2 + 1;
            let mut op = Operator::new(2, OperatorType::DiscreteHS);
            op.p = vec![i_c, i_f];
            op.o.write(0, 1, Complex64::new(1.0, 0.0));
            op.o.write(1, 0, Complex64::new(1.0, 0.0));
            op.set();
            op.g = Complex64::new(g_jk, 0.0);
            ops_v.push(op);
        }
        
        // Hubbard U on c and f (if any)
        // (Not implementing for now to keep it simple, but could be added)
        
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
    }

    fn obsert(&mut self, _nt: usize, _gt0: &[Mat<Complex64>], _g0t: &[Mat<Complex64>], _g00: &[Mat<Complex64>], _gtt: &[Mat<Complex64>], _phase: Complex64, _weight: f64) {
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
    fn test_kondo_init() {
        let lx = 4;
        let ly = 4;
        let t = 1.0;
        let jk = 2.0;
        let uc = 0.0;
        let uf = 0.0;
        let beta = 5.0;
        let dtau = 0.1;
        let kondo = Kondo::new(lx, ly, t, jk, uc, uf, beta, dtau);
        assert_eq!(kondo.n_sites, 16);
        assert_eq!(kondo.ltrot, 50);
        assert_eq!(kondo.op_v[0].len(), 16); // 16 unit cells * 1 bond (c-f) each
        assert_eq!(kondo.op_t[0].len(), 32); // 16 unit cells * 2 bonds (c-c) each
    }
}
