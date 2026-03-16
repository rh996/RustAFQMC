use alm_algebra::{Operator, OperatorType, Lattice, Configuration};
use crate::Hamiltonian;
use alm_analysis::ScalarObservable;
use faer::Mat;
use num_complex::Complex64;

pub struct Hubbard {
    pub lattice: Lattice,
    pub n_sites: usize,
    pub t: f64,
    pub u: f64,
    pub beta: f64,
    pub dtau: f64,
    pub ltrot: usize,
    pub op_v: Vec<Vec<Operator>>,
    pub op_t: Vec<Vec<Operator>>,
    pub obs_energy: ScalarObservable,
    pub obs_double_occ: ScalarObservable,
}

impl Hubbard {
    pub fn new(lx: usize, ly: usize, t: f64, u: f64, beta: f64, dtau: f64) -> Self {
        let n_sites = lx * ly;
        let ltrot = (beta / dtau).round() as usize;
        let lattice = Lattice::new_square(lx, ly);
        
        let mut hubbard = Self {
            lattice,
            n_sites,
            t,
            u,
            beta,
            dtau,
            ltrot,
            op_v: vec![Vec::new(); 2],
            op_t: vec![Vec::new(); 2],
            obs_energy: ScalarObservable::new("Energy"),
            obs_double_occ: ScalarObservable::new("Double Occupancy"),
        };
        
        hubbard.init();
        hubbard
    }
}

impl Hamiltonian for Hubbard {
    fn init(&mut self) {
        let lx = (self.n_sites as f64).sqrt() as usize; // Simplification for square
        let ly = lx;
        
        // 1. Hopping operators
        let mut ops_t = Vec::new();
        for y in 0..ly {
            for x in 0..lx {
                let i = y * lx + x;
                // Horizontal bond (i, i+1)
                let ix = y * lx + (x + 1) % lx;
                let mut op = Operator::new(2, OperatorType::Ising);
                op.p = vec![i, ix];
                op.o.write(0, 1, Complex64::new(-self.dtau * self.t, 0.0));
                op.o.write(1, 0, Complex64::new(-self.dtau * self.t, 0.0));
                op.set();
                op.g = Complex64::new(1.0, 0.0);
                ops_t.push(op);
                
                // Vertical bond (i, i+lx)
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
        self.op_t[0] = ops_t.clone();
        self.op_t[1] = ops_t;

        // 2. Interaction operators (Discrete HS for Hubbard U)
        // For Hubbard U > 0, we use magnetic decoupling:
        // exp(-dtau * U * n_up * n_down) = exp(-dtau * U/2 * (n_up + n_down)) * exp(dtau * U/2 * (n_up - n_down)^2)
        // The first part is a chemical potential shift.
        // The second part is decoupled: exp(dtau * U/2 * (n_up - n_down)^2) = 1/2 * sum_{s=+-1} exp(s * gamma * (n_up - n_down))
        // where cosh(gamma) = exp(dtau * U / 2)
        
        let gamma = ( (self.dtau * self.u / 2.0).exp() ).acosh();
        let mut ops_v_up = Vec::new();
        let mut ops_v_down = Vec::new();
        for i in 0..self.n_sites {
            // Up flavor
            let mut op_up = Operator::new(1, OperatorType::DiscreteHS);
            op_up.p = vec![i];
            op_up.o.write(0, 0, Complex64::new(1.0, 0.0));
            op_up.set();
            op_up.g = Complex64::new(gamma, 0.0);
            ops_v_up.push(op_up);

            // Down flavor
            let mut op_down = Operator::new(1, OperatorType::DiscreteHS);
            op_down.p = vec![i];
            op_down.o.write(0, 0, Complex64::new(1.0, 0.0));
            op_down.set();
            op_down.g = Complex64::new(-gamma, 0.0); // Opposite sign for magnetic
            ops_v_down.push(op_down);
        }
        self.op_v[0] = ops_v_up;
        self.op_v[1] = ops_v_down;

        // Also add the chemical potential shift -dtau * U/2 to the hopping part (diagonal)
        // or just recognize it's a constant shift if we are at half-filling.
        // ALF usually adds it to Op_T or as a separate potential.
        // Let's add it to Op_T as a diagonal term on each site.
        for nf in 0..2 {
            for i in 0..self.n_sites {
                let mut op = Operator::new(1, OperatorType::Ising);
                op.p = vec![i];
                op.o.write(0, 0, Complex64::new(-self.dtau * self.u / 2.0, 0.0));
                op.set();
                op.g = Complex64::new(1.0, 0.0);
                self.op_t[nf].push(op);
            }
        }
    }

    fn op_v(&self) -> &[Vec<Operator>] {
        &self.op_v
    }

    fn op_t(&self) -> &[Vec<Operator>] {
        &self.op_t
    }

    fn s0(&self, _n: usize, _nt: usize, _hs_new: Complex64, _config: &Configuration) -> f64 {
        1.0 // Ratio for Discrete HS is 1 if we only consider the operator part
    }

    fn obser(&mut self, gr: &[Mat<Complex64>], phase: Complex64, _ntau: usize, weight: f64) {
        let mut kinetic = Complex64::new(0.0, 0.0);
        let mut potential = Complex64::new(0.0, 0.0);
        let mut double_occ = Complex64::new(0.0, 0.0);

        // 1. Kinetic energy (Hopping part)
        // For Hubbard on square lattice: -t sum_{<ij>, s} (c_is^dag c_js + H.c.)
        // <c_is^dag c_js> = gr_s(j, i)  if we use gr(i, j) = <c_i c_j^dag> = delta_ij - <c_j^dag c_i>
        // So <c_j^dag c_i> = delta_ij - gr(i, j)
        for s in 0..2 {
            for y in 0..self.lattice.ly {
                for x in 0..self.lattice.lx {
                    let i = y * self.lattice.lx + x;
                    let ix = y * self.lattice.lx + (x + 1) % self.lattice.lx;
                    let iy = ((y + 1) % self.lattice.ly) * self.lattice.lx + x;
                    
                    // Horizontal bond
                    kinetic += -self.t * ( (Complex64::new(0.0, 0.0) - gr[s].read(i, ix)) + (Complex64::new(0.0, 0.0) - gr[s].read(ix, i)) );
                    // Vertical bond
                    kinetic += -self.t * ( (Complex64::new(0.0, 0.0) - gr[s].read(i, iy)) + (Complex64::new(0.0, 0.0) - gr[s].read(iy, i)) );
                }
            }
        }

        // 2. Potential energy U sum_i <n_i_up * n_i_down>
        // <n_up * n_down> = <n_up> <n_down> if we ignore correlations for a single-particle operator measurement? 
        // No, we need the decoupling logic. But ALF's Plain Vanilla Hubbard uses:
        // ZPot = ZPot + Grc(i,i,1) * Grc(i,i, 2)
        // where Grc(i,i,s) = <c_is^dag c_is> = 1 - gr_s(i, i)
        for i in 0..self.n_sites {
            let n_up = Complex64::new(1.0, 0.0) - gr[0].read(i, i);
            let n_down = Complex64::new(1.0, 0.0) - gr[1].read(i, i);
            let d = n_up * n_down;
            potential += self.u * d;
            double_occ += d;
        }

        let energy = (kinetic + potential) * phase;
        self.obs_energy.add_bin(energy, weight * phase.re);
        self.obs_double_occ.add_bin(double_occ / (self.n_sites as f64) * phase, weight * phase.re);
    }

    fn obsert(&mut self, _nt: usize, _gt0: &[Mat<Complex64>], _g0t: &[Mat<Complex64>], _g00: &[Mat<Complex64>], _gtt: &[Mat<Complex64>], _phase: Complex64, _weight: f64) {
        // TODO: Implement time-displaced observables
    }

    fn weight_reconstruction(&self, _weight: &mut [Complex64]) {
        // No reconstruction needed for basic Hubbard
    }

    fn gr_reconstruction(&self, _gr: &mut Mat<Complex64>) {
        // No reconstruction needed for basic Hubbard
    }
}
