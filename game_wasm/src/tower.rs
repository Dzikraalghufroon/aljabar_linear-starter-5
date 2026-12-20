pub const EPS: f64 = 1e-6;

pub type Mat2 = [[f64; 2]; 2];
pub type Vec3 = [f64; 3];

/// PROGRAM 8 (Minggu 10): Periksa syarat subruang pada sampel.
///
/// `in_set` adalah aturan keanggotaan himpunan bagian dari R^3.
/// Kembalikan `true` hanya jika ketiga syarat terpenuhi pada sampel:
/// 1. vektor nol anggota himpunan,
/// 2. untuk setiap pasangan sampel yang anggota, u + v juga anggota,
/// 3. untuk setiap skalar dan sampel yang anggota, k * u juga anggota.
///
/// Sampel yang bukan anggota diabaikan. Skalar `NaN` atau ±∞ membuat hasil `false`.
/// Hasil `true` hanya berlaku untuk sampel yang diperiksa.
pub fn is_subspace_under_samples(
    in_set: impl Fn(Vec3) -> bool,
    samples: &[Vec3],
    scalars: &[f64],
) -> bool {
    if scalars.iter().any(|k| !k.is_finite()) {
        return false;
    }
    if !in_set([0.0; 3]) {
        return false;
    }
    let finite = |v: Vec3| v.iter().all(|x| x.is_finite());
    let members: Vec<Vec3> = samples.iter().copied().filter(|&u| finite(u) && in_set(u)).collect();
    for &u in &members {
        for &v in &members {
            let sum = [u[0] + v[0], u[1] + v[1], u[2] + v[2]];
            if !finite(sum) || !in_set(sum) {
                return false;
            }
        }
        for &k in scalars {
            let scaled = [k * u[0], k * u[1], k * u[2]];
            if !finite(scaled) || !in_set(scaled) {
                return false;
            }
        }
    }
    true
}

/// PROGRAM 10 (Minggu 12): Ortogonalisasi dan normalisasi Gram-Schmidt di R^3.
///
/// Kembalikan `[e1, e2, e3]` yang ortonormal dan menjangkau ruang yang sama
/// dengan vektor input, dengan `e1` sejajar `v1` dan `span(e1, e2) = span(v1, v2)`.
/// Tanda tiap vektor basis bebas.
/// Kembalikan `None` jika ada residual yang normanya <= EPS atau ada masukan
/// yang tidak berhingga.
pub fn gram_schmidt_3d(v1: Vec3, v2: Vec3, v3: Vec3) -> Option<[Vec3; 3]> {
    let dot = |a: Vec3, b: Vec3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let norm = |v: Vec3| {
        let m = v.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
        if m == 0.0 {
            0.0
        } else {
            m * ((v[0] / m).powi(2) + (v[1] / m).powi(2) + (v[2] / m).powi(2)).sqrt()
        }
    };
    let normalize = |v: Vec3| {
        let n = norm(v);
        [v[0] / n, v[1] / n, v[2] / n]
    };
    if [v1, v2, v3].iter().flatten().any(|x| !x.is_finite()) {
        return None;
    }
    if norm(v1) <= EPS {
        return None;
    }
    let e1 = normalize(v1);
    let p2 = dot(v2, e1);
    let u2 = [v2[0] - p2 * e1[0], v2[1] - p2 * e1[1], v2[2] - p2 * e1[2]];
    if norm(u2) <= EPS {
        return None;
    }
    let e2 = normalize(u2);
    let p3a = dot(v3, e1);
    let p3b = dot(v3, e2);
    let u3 = [
        v3[0] - p3a * e1[0] - p3b * e2[0],
        v3[1] - p3a * e1[1] - p3b * e2[1],
        v3[2] - p3a * e1[2] - p3b * e2[2],
    ];
    if norm(u3) <= EPS {
        return None;
    }
    let e3 = normalize(u3);
    Some([e1, e2, e3])
}

/// PROGRAM 11 (Minggu 13): Transformasi linear pada vektor, T(v) = A v.
///
/// `col0` dan `col1` adalah kolom pertama dan kedua dari A.
pub fn apply_linear_transform(col0: [f64; 2], col1: [f64; 2], v: [f64; 2]) -> [f64; 2] {
    [col0[0] * v[0] + col1[0] * v[1], col0[1] * v[0] + col1[1] * v[1]]
}

/// Transformasi linear pada ruang matriks 2 x 2, T(M) = A M B.
///
/// `a`, `m`, `b` disimpan baris per baris: `a[0]` adalah baris pertama A.
/// Perkalian dari kiri (A) dan dari kanan (B) keduanya diterapkan.
pub fn apply_matrix_operator(a: Mat2, m: Mat2, b: Mat2) -> Mat2 {
    let mul = |x: Mat2, y: Mat2| {
        [
            [
                x[0][0] * y[0][0] + x[0][1] * y[1][0],
                x[0][0] * y[0][1] + x[0][1] * y[1][1],
            ],
            [
                x[1][0] * y[0][0] + x[1][1] * y[1][0],
                x[1][0] * y[0][1] + x[1][1] * y[1][1],
            ],
        ]
    };
    mul(mul(a, m), b)
}

/// MINGGU 14: Nilai eigen matriks 2 x 2 dari persamaan karakteristik.
///
/// `det(A - lambda I) = lambda^2 - tr(A) lambda + det(A) = 0`.
/// Kembalikan `Some((kecil, besar))` terurut menaik. Diskriminan dalam toleransi
/// EPS dianggap nol. Kembalikan `None` jika nilai eigen kompleks atau masukan tak hingga.
pub fn eigenvalues_2x2(_a: Mat2) -> Option<(f64, f64)> {
    todo!("Hitung trace dan determinan, lalu selesaikan persamaan kuadratnya.")
}

/// MINGGU 14: Satu vektor basis ruang eigen untuk `lambda`, yaitu penyelesaian
/// tak nol dari `(A - lambda I) x = 0`.
///
/// Kembalikan `None` jika `lambda` bukan nilai eigen dari A.
/// Kelipatan skalar tak nol dari vektor eigen juga merupakan jawaban yang benar.
pub fn eigenspace_basis_2x2(_a: Mat2, _lambda: f64) -> Option<[f64; 2]> {
    todo!("Bentuk A - lambda I, lalu cari satu penyelesaian tak nol.")
}

/// MINGGU 14: Periksa apakah `v` bukan nol adalah vektor eigen untuk `lambda`.
///
/// Syaratnya `||v|| > EPS` dan `||A v - lambda v|| <= tol * ||v||`.
/// Di atas ambang norma tersebut, toleransi residu bersifat relatif terhadap
/// skala vektor. Kembalikan `false` jika ada masukan yang tidak berhingga
/// atau jika `tol < 0`.
pub fn verify_eigenvector(_a: Mat2, _lambda: f64, _v: [f64; 2], _tol: f64) -> bool {
    todo!("Periksa ||A v - lambda v|| relatif terhadap ||v||.")
}

#[cfg(test)]
mod tests;
