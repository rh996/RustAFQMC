use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use alm_algebra::Lattice;
use ndarray::{Array2, Array3, Axis};

#[derive(Debug, Clone)]
pub struct EqualTimeObservable {
    pub name: String,
    pub bins: Vec<Array2<Complex64>>,
    pub ave_sign: Vec<f64>,
    pub lattice: Lattice,
}

impl EqualTimeObservable {
    pub fn new(name: &str, lattice: Lattice) -> Self {
        Self {
            name: name.to_string(),
            bins: Vec::new(),
            ave_sign: Vec::new(),
            lattice,
        }
    }

    pub fn add_bin(&mut self, val: Array2<Complex64>, sign: f64) {
        self.bins.push(val);
        self.ave_sign.push(sign);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScalarObservable {
    pub name: String,
    pub data: Vec<Complex64>,
    pub ave_sign: Vec<f64>,
}

impl ScalarObservable {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            data: Vec::new(),
            ave_sign: Vec::new(),
        }
    }

    pub fn add_bin(&mut self, val: Complex64, sign: f64) {
        self.data.push(val);
        self.ave_sign.push(sign);
    }

    pub fn analyze(&self) -> (Complex64, Complex64) {
        if self.data.is_empty() {
            return (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0));
        }
        let mut normalized_data = Vec::with_capacity(self.data.len());
        for i in 0..self.data.len() {
            normalized_data.push(self.data[i] / self.ave_sign[i]);
        }
        jackknife_complex(&normalized_data)
    }
}

/// Jackknife resampling for complex scalar observables.
pub fn jackknife_complex(data: &[Complex64]) -> (Complex64, Complex64) {
    let n = data.len();
    if n < 2 {
        return (
            data.get(0).cloned().unwrap_or(Complex64::new(0.0, 0.0)),
            Complex64::new(0.0, 0.0),
        );
    }

    let sum: Complex64 = data.iter().sum();
    let mean = sum / (n as f64);

    let mut jack_samples = Vec::with_capacity(n);
    for i in 0..n {
        let sample = (sum - data[i]) / ((n - 1) as f64);
        jack_samples.push(sample);
    }

    let mut var_re = 0.0;
    let mut var_im = 0.0;
    for sample in jack_samples {
        var_re += (sample.re - mean.re).powi(2);
        var_im += (sample.im - mean.im).powi(2);
    }

    let factor = (n - 1) as f64 / (n as f64);
    let error_re = (factor * var_re).sqrt();
    let error_im = (factor * var_im).sqrt();

    (mean, Complex64::new(error_re, error_im))
}

pub fn jackknife_real(data: &[f64]) -> (f64, f64) {
    let n = data.len();
    if n < 2 {
        return (data.get(0).cloned().unwrap_or(0.0), 0.0);
    }

    let sum: f64 = data.iter().sum();
    let mean = sum / (n as f64);

    let mut jack_samples = Vec::with_capacity(n);
    for i in 0..n {
        let sample = (sum - data[i]) / ((n - 1) as f64);
        jack_samples.push(sample);
    }

    let mut var = 0.0;
    for sample in jack_samples {
        var += (sample - mean).powi(2);
    }

    let factor = (n - 1) as f64 / (n as f64);
    let error = (factor * var).sqrt();

    (mean, error)
}

pub fn autocorrelation_real(data: &[f64], max_lag: usize) -> Vec<f64> {
    let n = data.len();
    if n == 0 { return vec![]; }
    let sum: f64 = data.iter().sum();
    let mean = sum / (n as f64);
    
    let mut var = 0.0;
    for x in data {
        var += (x - mean).powi(2);
    }
    var /= n as f64;

    if var.abs() < 1e-18 {
        return vec![1.0; max_lag.min(n)];
    }

    let mut rho = Vec::with_capacity(max_lag.min(n));
    for t in 0..max_lag.min(n) {
        let mut c_t = 0.0;
        for i in 0..(n - t) {
            c_t += (data[i] - mean) * (data[i + t] - mean);
        }
        c_t /= (n - t) as f64;
        rho.push(c_t / var);
    }
    rho
}

pub fn estimate_tau_int(rho: &[f64]) -> f64 {
    let mut tau = 0.5;
    for (_t, &r) in rho.iter().enumerate().skip(1) {
        if r < 0.0 || r < 0.05 {
            break;
        }
        tau += r;
    }
    tau
}
