use alm_algebra::{Operator, OperatorType, Lattice, Configuration};
use crate::Hamiltonian;
use faer::Mat;
use num_complex::Complex64;

pub struct LRC {
    pub lattice: Lattice,
    pub n_sites: usize,
    pub t: f64,
    pub u: f64,
    pub alpha: f64,
    pub beta: f64,
    pub dtau: f64,
    pub ltrot: usize,
    pub op_v: Vec<Vec<Operator>>,
    pub op_t: Vec<Vec<Operator>>,
    pub v_int: Mat<f64>,
    pub v_int_inv: Mat<f64>,
}

impl LRC {
    pub fn new(lx: usize, ly: usize, t: f64, u: f64, alpha: f64, beta: f64, dtau: f64) -> Self {
        let n_sites = lx * ly;
        let ltrot = (beta / dtau).round() as usize;
        let lattice = Lattice::new_square(lx, ly);
        
        // Initialize V_int (Coulomb potential)
        let mut v_int = Mat::zeros(n_sites, n_sites);
        for i in 0..n_sites {
            for j in 0..n_sites {
                let dist = lattice.dist(i, j);
                if i == j {
                    v_int.write(i, j, u);
                } else {
                    v_int.write(i, j, u * alpha / dist);
                }
            }
        }
        
        // Invert V_int
        let v_int_inv = v_int.full_piv_lu().inverse();

        let mut model = Self {
            lattice,
            n_sites,
            t,
            u,
            alpha,
            beta,
            dtau,
            ltrot,
            op_v: vec![Vec::new(); 1],
            op_t: vec![Vec::new(); 1],
            v_int,
            v_int_inv,
        };
        
        model.init();
        model
    }
}

impl Hamiltonian for LRC {
    fn init(&mut self) {
        let lx = (self.n_sites as f64).sqrt() as usize;
        let ly = lx;
        
        // 1. Hopping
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

        // 2. Interaction (Continuous fields for LRC)
        let mut ops_v = Vec::new();
        for i in 0..self.n_sites {
            let mut op = Operator::new(1, OperatorType::ContinuousScalarHS);
            op.p = vec![i];
            op.o.write(0, 0, Complex64::new(1.0, 0.0));
            op.set();
            op.g = Complex64::new(0.0, -self.dtau); // i * dtau * phi * (n-1)
            op.alpha = Complex64::new(-0.5, 0.0);
            ops_v.push(op);
        }
        self.op_v[0] = ops_v;
    }

    fn op_v(&self) -> &[Vec<Operator>] {
        &self.op_v
    }

    fn op_t(&self) -> &[Vec<Operator>] {
        &self.op_t
    }

    fn s0(&self, n: usize, nt: usize, hs_new: Complex64, config: &Configuration) -> f64 {
        // S0 = sum_{i,j} dtau * phi_i * V_inv_ij * phi_j / 4
        // Delta S0 for flipping/changing phi_n at time nt:
        let phi_new = hs_new.re;
        let phi_old = config.f.read(n, nt);
        let mut x = 0.0;
        for j in 0..self.n_sites {
            x += config.f.read(j, nt) * self.v_int_inv.read(j, n);
        }
        let delta_phi = phi_new - phi_old;
        let diff = 2.0 * x * delta_phi + self.v_int_inv.read(n, n) * delta_phi * delta_phi;
        (-self.dtau * diff / 4.0).exp()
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
