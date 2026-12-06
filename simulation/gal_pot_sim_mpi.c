/*
 * gal_pot_sim_mpi.c   (MPI + OpenMP ハイブリッド並列版)
 *
 * 銀河ポテンシャル中のテスト粒子シミュレーション
 *   ハロー : NFW,  バルジ : Hernquist,  円盤 : Miyamoto-Nagai,  バー : 回転する 2 重極摂動
 *   単位系: 長さ kpc, 時間 Myr, 質量 Msun
 *
 * ■ 並列化の方針
 *   テスト粒子は互いに力を及ぼさないので、粒子を各プロセス (MPI rank) に等分して割り当てるだけで済み、
 *   計算中のプロセス間通信は一切要らない (embarrassingly parallel)。通信が起きるのは
 *     ・時間刻みの決定 (全粒子の最大の dt = MPI_Allreduce, 開始時の 1 回)
 *     ・ファイル出力 (MPI-IO の集団書き込み。全プロセスが 1 つのファイルの自分の担当位置に書く)
 *   だけ。プロセス内は OpenMP でスレッド並列。
 *   使うコア数 = (MPI プロセス数) × (1 プロセスあたりのスレッド数)
 *
 * ■ 結果はコア数によらず同じ
 *   乱数は粒子の通し番号ごとに初期化する (rng_seed_particle)。そのため、初期条件も時間発展もプロセス数・
 *   スレッド数に依存せず、出力ファイルは (ビット単位で) 同一になる。
 *
 * ■ コンパイルと実行
 *   (1) MPI + OpenMP:
 *       mpicc -O3 -march=native -fopenmp -DUSE_MPI gal_pot_sim_mpi.c -o gal_pot_sim_mpi -lm
 *       mpirun -np 4 ./gal_pot_sim_mpi 1000000 10000 1 8     # 4 プロセス x 8 スレッド = 32 コア
 *       mpirun -np 32 ./gal_pot_sim_mpi 1000000 10000 1 1    # 32 プロセス x 1 スレッド (MPI のみ)
 *   (2) MPI なし (OpenMP のみ / 逐次):
 *       gcc -O3 -march=native -fopenmp gal_pot_sim_mpi.c -o gal_pot_sim -lm
 *       ./gal_pot_sim 1000000 10000 1 8                      # 8 スレッド
 *   引数: ./プログラム [粒子数] [終了時刻 Myr] [乱数シード] [1 プロセスあたりのスレッド数]
 *   スレッド数を省略 (または 0) すると環境変数 OMP_NUM_THREADS (未設定なら全コア) を使う。
 *   速度分散つきの初期条件にするときは、コンパイルに -DVEL_DISPERSION=1 を追加する。
 *
 * ■ Slurm の例 (4 ノード x 各 32 コア = 128 コア)
 *   #SBATCH --nodes=4  --ntasks-per-node=1  --cpus-per-task=32
 *   srun ./gal_pot_sim_mpi 4000000 10000 1 32
 *
 * ■ 出力 (バイナリ 1 ファイル OUT_DIR/bar_orbit.bin、リトルエンディアン)
 *   [ヘッダ 128 byte] uint64 x 16 : word0 マジック, word1 N, word2 スナップショット数, word3 列数(=7),
 *        word4-11 (double x 8): Omega_b[1/Myr], KMS_TO_KPCMYR, t_growth[Myr], BAR_EPS, BAR_SIZE[kpc], t_start, 0, 0
 *   [E_J(t_start)] double x N
 *   [スナップショット] x nsnap
 *     形式 "BARORB02" (既定。OUT_VEL_HALF=1): 1 個 = 8 + 22 N byte
 *        double t / float32 x[N], y[N], z[N] [kpc] / float16 vx[N], vy[N], vz[N] [km/s] / float32 dEJ[N]
 *     形式 "BARORB01" (-DOUT_VEL_HALF=0): 1 個 = 8 + 28 N byte  (速度も float32)
 *        dEJ = E_J(t) - E_J(t_start) [(kpc/Myr)^2]
 *   float16 (IEEE 754 binary16) は有効数字 約 3 桁 (250 km/s で 0.06 km/s の丸め)。
 *   速度分散 10 km/s 以上の統計量には影響しない (ジーンズ方程式の推定 v_c の変化 < 0.001 km/s で確認)。
 */
#define _FILE_OFFSET_BITS 64      /* 2GB を超えるファイルでも fseeko で位置指定できるように */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/stat.h>
#include <sys/types.h>
#ifdef USE_MPI
#include <mpi.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

typedef double real;

/* ================= 単位・定数 ================= */
#define PI_VAL        3.141592653589793238462643383279502884
#define KMS_TO_KPCMYR  1.022712165e-3              /* 1 km/s = 1.0227e-3 kpc/Myr */
/* G = 4.30091727e-6 kpc (km/s)^2 / Msun  ->  kpc^3 / Msun / Myr^2 に換算 */
#define G_GRAV         (4.30091727e-6 * KMS_TO_KPCMYR * KMS_TO_KPCMYR)

/* ================= 軸対称ポテンシャルのパラメータ ================= */
/* 太陽位置 R=8kpc で v_c ≈ 230 km/s になるように調整した MW 風の値 */
#define M_HALO    5.0e11   /* NFW: M0 = 4 pi rho0 rs^3 [Msun] */
#define RS_HALO   15.0     /* NFW scale radius [kpc] */
#define M_BULGE   5.0e9    /* Hernquist mass [Msun] */
#define A_BULGE   0.6      /* Hernquist scale length [kpc] */
#define M_DISK    6.8e10   /* Miyamoto-Nagai mass [Msun] */
#define A_DISK    3.0      /* MN scale length [kpc] */
#define B_DISK    0.28     /* MN scale height [kpc] */
#define SOFT2     1.0e-6   /* ソフトニング長の2乗 [kpc^2] (r=0 での 0 割り防止) */

/* ================= バーのパラメータ ================= */
#define BAR_SIZE          2.0      /* bar size [kpc] */
#ifndef BAR_EPS
#define BAR_EPS           0.05     /* 摂動の強さ。Phi_axisym<0 なので ε>0 でバー軸方向がポテンシャルの谷 */
#endif
#define PATTERN_SPEED     (-37.5)  /* [km/s/kpc] 負 = 時計回り */
#define OMEGA_B           (PATTERN_SPEED * KMS_TO_KPCMYR) /* [1/Myr] */
#define BAR_GROWTH_TURNS  5.0      /* バー端(R=BAR_SIZE)の円運動で何周かけて成長させるか */

/* ================= 初期条件の設定 ================= */
#define RD_INIT      4.71   /* 初期粒子分布の指数円盤スケール長 [kpc] */
#define R_MIN_INIT   0.05   /* 初期半径の下限 [kpc] (ソフトニング長 1e-3 kpc より十分大きく) */
#define R_MAX_INIT   15.0   /* 初期半径の上限 [kpc] */
#define Z_SCALE      0.3    /* 鉛直方向の指数分布のスケール高 [kpc]:  p(z) ∝ exp(-|z|/Z_SCALE) */
#define Z_MAX        2.0    /* |z| の上限 [kpc] (これより外には撒かない) */
#define SIGMA_Z_KMS  0.0    /* 鉛直速度分散 [km/s]。0 なら vz=0 (冷たい)。VEL_DISPERSION=0 のときだけ使う */

/* ---- 速度分散つきの初期条件 (-DVEL_DISPERSION=1 でコンパイルしたときだけ有効。既定は 0 = 円速度のみ) ---- */
#ifndef VEL_DISPERSION
#define VEL_DISPERSION 0
#endif
#define SIGMA_R_REF_KMS   35.0           /* R=R_SIGMA_REF での動径方向の速度分散 sigma_R [km/s] */
#define R_SIGMA_REF       8.0            /* 上の sigma_R の基準半径 [kpc] */
#define R_SIGMA_SCALE     (2.0 * RD_INIT) /* sigma_R ∝ exp(-R/R_SIGMA_SCALE) */
#define SIGMA_R_MAX_FRAC  0.4            /* 中心付近で sigma_R が円速度の何割を超えないようにするか */
#define SIGMA_Z_NU_FACTOR 1.0            /* sigma_z = SIGMA_Z_NU_FACTOR * nu0 * Z_SCALE (nu0: 円盤面の鉛直振動数)。厚みが保たれるように試して決めた値 */
#define VEL_CLIP          3.0            /* ガウス分布を ±VEL_CLIP sigma で打ち切る */
#define VBAR_MIN_FRAC     0.2            /* 平均回転速度の下限 (円速度に対する比) */

/* ================= 時間刻み・出力の設定 ================= */
#define DT_FRAC      0.01   /* 各粒子の dt = DT_FRAC * 2π / (最大の角振動数) */
#define R_PERI_FRAC  0.25   /* 近点半径 R_p の何割の半径で振動数を評価するか (バーで近点が内側へ寄る分の安全率) */
#define R_FLOOR      0.01   /* 振動数を評価する半径の下限 [kpc] (ソフトニング長の 10 倍) */
#define K_MAX        12     /* 階層の上限。最小刻み = H / 2^K_MAX */
#define OUT_DT       20.0   /* スナップショット出力間隔 [Myr] */
#define OUT_DIR      "./data_files"             /* 出力ディレクトリ */
#define OUT_FILE     OUT_DIR "/bar_orbit.bin"   /* 出力ファイル (文字列リテラルの連結) */

#define HDR_WORDS    16     /* ヘッダの 8byte ワード数 (= 128 byte) */
#define N_FCOL       7      /* スナップショット 1 個あたりの列数: x,y,z,vx,vy,vz,dEJ */
#ifndef OUT_VEL_HALF
#define OUT_VEL_HALF 1      /* 1: 速度を float16 で保存 (形式 BARORB02, 22 byte/粒子) / 0: float32 (形式 BARORB01, 28 byte/粒子) */
#endif
#if OUT_VEL_HALF
#define VEL_BYTES    2
#define OUT_MAGIC    "BARORB02"
#else
#define VEL_BYTES    4
#define OUT_MAGIC    "BARORB01"
#endif
#define SNAP_PER_PART (4 * 3 + VEL_BYTES * 3 + 4)   /* 1 粒子・1 スナップショットあたりの byte 数 */

static real g_t_growth;      /* バー成長時間 [Myr] */

/* ================= 乱数 (xorshift64*) ================= */
static uint64_t rng_state = 88172645463325252ULL;
#pragma omp threadprivate(rng_state)   /* OpenMP の各スレッドが自分用の状態を持つ */

/* 粒子の通し番号 idx ごとに乱数を初期化する。→ 粒子 idx の初期条件は、プロセス数・スレッド数に関係なく常に同じ */
static void rng_seed_particle(uint64_t seed, uint64_t idx) {
    uint64_t z = seed * 0x9E3779B97F4A7C15ULL + (idx + 1) * 0xD1B54A32D192ED03ULL;   /* splitmix64 でかき混ぜる */
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    rng_state = z ? z : 88172645463325252ULL;
    for (int i = 0; i < 8; i++) {                         /* 空回し */
        rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25; rng_state ^= rng_state >> 27;
    }
}
/* (0,1) の一様乱数 (53bit) */
static inline real urand(void) {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    uint64_t r = rng_state * 2685821657736338717ULL;
    return ((real)(r >> 11) + 0.5) / 9007199254740992.0;
}
static inline real Uniform(real lo, real hi) { return lo + (hi - lo) * urand(); }

/* 標準正規分布 (Box-Muller 法) */
static real gauss(void) {
    real u1 = urand(), u2 = urand();
    return sqrt(-2.0 * log(u1)) * cos(2.0 * PI_VAL * u2);
}

/* [r_min,r_max] で dN/dR ∝ R exp(-R/Rd) (= 面密度 exp(-R/Rd) の円盤) に従う R を生成 */
static real R_exp_disk_range(real Rd, real r_min, real r_max) {
    real cdf_min = exp(-r_min / Rd);
    real cdf_max = exp(-r_max / Rd);
    while (1) {
        real u = cdf_min - urand() * (cdf_min - cdf_max); /* exp(-R/Rd) の逆変換 */
        real R = -Rd * log(u);
        if (urand() < R / r_max) return R;                 /* R 重み付けの棄却法 */
    }
}

/* p(z) ∝ exp(-|z|/hz) (|z|<zmax で打ち切り) に従う z を生成。
 * z=0 で密度が最大、符号は 50% ずつ → 円盤面に対して上下対称。 */
static real z_exp_sym(real hz, real zmax) {
    real umin = exp(-zmax / hz);                 /* exp(-|z|/hz) の下限 (|z|=zmax のとき) */
    real u    = 1.0 - urand() * (1.0 - umin);    /* (umin, 1) の一様乱数 */
    real az   = -hz * log(u);                    /* |z|: 0〜zmax。逆変換法で密度 ∝ exp(-|z|/hz) */
    return (urand() < 0.5) ? az : -az;           /* 符号をランダムに */
}

/* ================= 軸対称ポテンシャル (NFW + Hernquist + Miyamoto-Nagai) ================= */
/* Phi と勾配 g = ∇Phi を同時に計算する。加速度は a = -g */
static inline void axisym_pot_grad(real x, real y, real z, real *phi, real g[3]) {
    real R2 = x * x + y * y;
    real r2 = R2 + z * z + SOFT2;
    real r  = sqrt(r2);

    /* --- NFW halo: Phi = -G M0 ln(1+r/rs)/r --- */
    real l     = log1p(r / RS_HALO);
    real phi_h = -G_GRAV * M_HALO * l / r;
    real dh    = G_GRAV * M_HALO * (l / r2 - 1.0 / (r * (r + RS_HALO))); /* dPhi/dr */

    /* --- Hernquist bulge: Phi = -G M/(r+a) --- */
    real rb    = r + A_BULGE;
    real phi_b = -G_GRAV * M_BULGE / rb;
    real db    = G_GRAV * M_BULGE / (rb * rb);                           /* dPhi/dr */

    real fr = (dh + db) / r;                                             /* (dPhi/dr)/r */
    g[0] = fr * x;
    g[1] = fr * y;
    g[2] = fr * z;

    /* --- Miyamoto-Nagai disk: Phi = -G M / sqrt(R^2 + (a + sqrt(z^2+b^2))^2) --- */
    real s    = sqrt(z * z + B_DISK * B_DISK);
    real as   = A_DISK + s;
    real D2   = R2 + as * as;
    real D    = sqrt(D2);
    real GMD3 = G_GRAV * M_DISK / (D2 * D);
    g[0] += GMD3 * x;
    g[1] += GMD3 * y;
    g[2] += GMD3 * as * z / s;

    *phi = phi_h + phi_b - G_GRAV * M_DISK / D;
}

/* ================= バー ================= */
typedef struct { real eps, c2, s2; } BarState;   /* eps(t), cos(2 Ω t), sin(2 Ω t) */

/* 時間依存の振幅 (5次の smoothstep; Dehnen 2000 型) */
static real epsilon_func(real t) {
    if (t <= 0.0) return 0.0;
    if (t >= g_t_growth) return BAR_EPS;
    real xi = 2.0 * t / g_t_growth - 1.0;
    return BAR_EPS * (3.0 / 16.0 * pow(xi, 5.0) - 5.0 / 8.0 * pow(xi, 3.0)
                      + 15.0 / 16.0 * xi + 0.5);
}

/* 時刻 t に関係する量は 1 ステップに 1 回だけ計算する (粒子ごとに計算しない) */
static BarState bar_state(real t) {
    BarState b;
    real ang = 2.0 * OMEGA_B * t;
    b.eps = epsilon_func(t);
    b.c2  = cos(ang);
    b.s2  = sin(ang);
    return b;
}

/*
 * Phi_bar = eps * g(R) * Q(x,y) * Phi0(x,y,z)
 *   g(R) = a / (R^2 + a^2)^{3/2},   a = BAR_SIZE
 *   Q    = R^2 cos(2(phi - Ω t)) = (x^2 - y^2) cos2Ωt + 2xy sin2Ωt
 */
static inline void total_accel(real x, real y, real z, const BarState *bs, real acc[3]) {
    real phi0, g[3];
    axisym_pot_grad(x, y, z, &phi0, g);

    real R2  = x * x + y * y;
    real q   = R2 + BAR_SIZE * BAR_SIZE;
    real q15 = q * sqrt(q);
    real gg  = BAR_SIZE / q15;                  /* g(R)        */
    real dg  = -3.0 * BAR_SIZE / (q15 * q);    /* dg/dx = dg*x, dg/dy = dg*y */

    real Q  = (x * x - y * y) * bs->c2 + 2.0 * x * y * bs->s2;
    real Qx = 2.0 * (x * bs->c2 + y * bs->s2);
    real Qy = 2.0 * (-y * bs->c2 + x * bs->s2);
    real e  = bs->eps;

    /* ∇Phi_bar = eps [ (∇g) Q Phi0 + g (∇Q) Phi0 + g Q ∇Phi0 ] */
    real bx = e * (dg * x * Q * phi0 + gg * Qx * phi0 + gg * Q * g[0]);
    real by = e * (dg * y * Q * phi0 + gg * Qy * phi0 + gg * Q * g[1]);
    real bz = e * (gg * Q * g[2]);              /* Phi0 が z 依存なのでバー力にも z 成分が出る */

    acc[0] = -(g[0] + bx);
    acc[1] = -(g[1] + by);
    acc[2] = -(g[2] + bz);
}

/* 全ポテンシャル (エネルギー計算用) */
static inline real total_pot(real x, real y, real z, const BarState *bs) {
    real phi0, g[3];
    axisym_pot_grad(x, y, z, &phi0, g);
    real R2 = x * x + y * y;
    real q  = R2 + BAR_SIZE * BAR_SIZE;
    real Q  = (x * x - y * y) * bs->c2 + 2.0 * x * y * bs->s2;
    return phi0 * (1.0 + bs->eps * BAR_SIZE / (q * sqrt(q)) * Q);
}

/* ================= 時間刻みの決定に使う補助関数 (軸対称成分のみ) ================= */
/* 赤道面 (z=0) 上の軸対称ポテンシャル Phi0(R, 0) */
static real phi_plane(real R) {
    real phi0, g[3];
    axisym_pot_grad(R, 0.0, 0.0, &phi0, g);
    return phi0;
}

/* 面内の円運動 (R, z=0) の角速度 Omega [1/Myr] */
static real omega_circ(real R) {
    real phi0, g[3];
    axisym_pot_grad(R, 0.0, 0.0, &phi0, g);
    return sqrt(g[0] / R);
}

/* 円盤面付近の鉛直振動数 nu [1/Myr]:  nu^2 = ∂^2Phi/∂z^2 ≈ (∂Phi/∂z)/z  (z を R の 10% にとる) */
static real nu_vert(real R) {
    real ze = 0.1 * R, phi0, g[3];
    axisym_pot_grad(R, 0.0, ze, &phi0, g);
    return sqrt(g[2] / ze);
}

/* 近点半径 R_p (赤道面上)。軸対称ポテンシャルでは、粒子が到達できる領域は
 *     Phi0(R,z) + Lz^2/(2R^2) <= E
 * で決まる。赤道面上でこれを満たす最小の R を二分法で探す。 */
static real peri_radius(real R0, real E, real L) {
    real lo = R_FLOOR, hi = R0;                  /* 不変条件: f(lo) > 0 (届かない), f(hi) <= 0 (届く) */
    if (hi <= lo) return lo;
    if (phi_plane(lo) + 0.5 * L * L / (lo * lo) <= E) return lo;  /* 床の半径まで届く */
    for (int it = 0; it < 60; it++) {
        real mid = 0.5 * (lo + hi);
        if (phi_plane(mid) + 0.5 * L * L / (mid * mid) > E) lo = mid; else hi = mid;
    }
    return hi;
}

/* 粒子の初期状態から、その粒子に必要な時間刻み dt を決める。
 * 角振動数 w = max( Omega(r_ref), nu(r_ref), v_p/R_p ),  dt = DT_FRAC * 2π / w */
static real desired_dt(real x, real y, real z, real vx, real vy, real vz) {
    real phi0, g[3];
    axisym_pot_grad(x, y, z, &phi0, g);
    real R0 = sqrt(x * x + y * y);
    real E  = 0.5 * (vx * vx + vy * vy + vz * vz) + phi0;    /* 軸対称部分のエネルギー */
    real L  = fabs(x * vy - y * vx);                          /* |Lz| */

    real Rp  = peri_radius(R0, E, L);
    real vp2 = 2.0 * (E - phi_plane(Rp));                     /* 近点での速さの 2 乗 */
    if (vp2 < 0.0) vp2 = 0.0;
    real rref = R_PERI_FRAC * Rp;
    if (rref < R_FLOOR) rref = R_FLOOR;

    real w  = omega_circ(rref);
    real nu = nu_vert(rref);
    if (nu > w) w = nu;
    real wp = sqrt(vp2) / Rp;
    if (wp > w) w = wp;
    return DT_FRAC * 2.0 * PI_VAL / w;
}

#if VEL_DISPERSION
/* エピサイクル振動数 kappa [1/Myr]:  kappa^2 = R dOmega^2/dR + 4 Omega^2 */
static real kappa_epi(real R) {
    real d  = 1.0e-3 * R;
    real op = omega_circ(R + d), om = omega_circ(R - d), o0 = omega_circ(R);
    real k2 = R * (op * op - om * om) / (2.0 * d) + 4.0 * o0 * o0;
    return sqrt(k2 > 0.0 ? k2 : 0.0);
}
/* 打ち切り付き標準正規乱数 (|g| <= c) */
static real gauss_clip(real c) {
    real g;
    do { g = gauss(); } while (fabs(g) > c);
    return g;
}
#endif

/* ================= 粒子データ (ヒープ上の SoA) ================= */
typedef struct {
    real *x, *y, *z, *vx, *vy, *vz, *ax, *ay, *az;
    unsigned char *lev;   /* 粒子ごとの階層 k (dt_i = H / 2^k)。0〜K_MAX なので 1 byte で足りる */
} Particles;

static real *alloc_real(size_t n) {
    real *p = (real *)malloc((n ? n : 1) * sizeof(real));   /* n=0 のプロセスでも 1 要素確保 */
    if (!p) { fprintf(stderr, "メモリ確保失敗 (%zu 要素)\n", n); exit(1); }
    return p;
}
static void alloc_particles(Particles *p, size_t n) {
    p->x = alloc_real(n);  p->y = alloc_real(n);  p->z = alloc_real(n);
    p->vx = alloc_real(n); p->vy = alloc_real(n); p->vz = alloc_real(n);
    p->ax = alloc_real(n); p->ay = alloc_real(n); p->az = alloc_real(n);
    p->lev = (unsigned char *)malloc(n ? n : 1);
    if (!p->lev) { fprintf(stderr, "メモリ確保失敗 (lev)\n"); exit(1); }
}
static void free_particles(Particles *p) {
    free(p->x); free(p->y); free(p->z); free(p->vx); free(p->vy); free(p->vz);
    free(p->ax); free(p->ay); free(p->az);
    free(p->lev);
}

/* ヤコビ積分 E_J = v^2/2 + Phi - Omega_b*Lz  (バー成長後は保存) */
static inline real jacobi(const Particles *p, size_t i, const BarState *bs) {
    real v2 = p->vx[i] * p->vx[i] + p->vy[i] * p->vy[i] + p->vz[i] * p->vz[i];
    real Lz = p->x[i] * p->vy[i] - p->y[i] * p->vx[i];
    return 0.5 * v2 + total_pot(p->x[i], p->y[i], p->z[i], bs) - OMEGA_B * Lz;
}

/* float32 -> float16 (IEEE 754 binary16) のビット列。最近接偶数丸め。コンパイラの _Float16 に依存しない。 */
static inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t e    = (x >> 23) & 0xFFu;
    uint32_t m    = x & 0x7FFFFFu;
    if (e == 0xFFu) return (uint16_t)(sign | 0x7C00u | (m ? 0x200u : 0u));       /* inf / NaN */
    int32_t ne = (int32_t)e - 127 + 15;                                           /* float16 の指数 */
    if (ne >= 31) return (uint16_t)(sign | 0x7C00u);                              /* オーバーフロー -> inf */
    if (ne <= 0) {                                                                /* 非正規化数 or 0 */
        if (ne < -10) return (uint16_t)sign;
        m |= 0x800000u;
        int shift = 14 - ne;
        uint32_t half = m >> shift, rem = m & ((1u << shift) - 1u), mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u))) half++;
        return (uint16_t)(sign | half);
    }
    uint32_t half = ((uint32_t)ne << 10) | (m >> 13);
    uint32_t rem  = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) half++;                 /* 繰り上がりは指数に伝わってよい */
    return (uint16_t)(sign | half);
}

/* ================= バイナリ出力 (MPI-IO / 通常の stdio) =================
 * ファイル全体の構造は従来版と同じ。MPI 版では、全プロセスが同じファイルを開き、
 * 各プロセスが「自分の担当粒子 [i0, i0+n_loc) に対応する位置」に書き込む (MPI_File_write_at_all)。 */
#define HEADER_BYTES 128

typedef struct {
#ifdef USE_MPI
    MPI_File fh;
#else
    FILE    *fp;
#endif
    size_t   n_glob;    /* 全粒子数 N */
    size_t   n_loc;     /* このプロセスが担当する粒子数 */
    size_t   i0;        /* このプロセスの先頭粒子の通し番号 */
    int      rank;
    uint64_t nsnap;     /* 書き込み済みスナップショット数 */
    float   *buf;       /* 1 列分の変換用バッファ */
    double  *EJ0;       /* 初期のヤコビ積分 (dEJ の基準) : 担当粒子の分だけ */
} Output;

/* 全プロセスが呼ぶ書き込み: ファイルの offset [byte] から bytes 個を書く (bytes は 0 でもよい) */
static void out_write_all(Output *o, uint64_t off, const void *buf, size_t bytes) {
#ifdef USE_MPI
    if (bytes > 2000000000ULL) {   /* MPI の count は int。1 プロセスあたり約 2GB を超える場合は粒子数 / プロセス数を見直す */
        fprintf(stderr, "1 回の書き込みが大きすぎます (%zu byte)。MPI プロセス数を増やしてください\n", bytes);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_File_write_at_all(o->fh, (MPI_Offset)off, buf, (int)bytes, MPI_BYTE, MPI_STATUS_IGNORE);
#else
    fseeko(o->fp, (off_t)off, SEEK_SET);
    if (bytes) fwrite(buf, 1, bytes, o->fp);
#endif
}

/* rank 0 だけが呼ぶ書き込み (ヘッダ・時刻・スナップショット数) */
static void out_write_root(Output *o, uint64_t off, const void *buf, size_t bytes) {
#ifdef USE_MPI
    MPI_File_write_at(o->fh, (MPI_Offset)off, buf, (int)bytes, MPI_BYTE, MPI_STATUS_IGNORE);
#else
    fseeko(o->fp, (off_t)off, SEEK_SET);
    fwrite(buf, 1, bytes, o->fp);
#endif
}

/* ヤコビ積分 E_J = v^2/2 + Phi - Omega_b*Lz  (バー成長後は保存) */
static inline real jacobi_i(const Particles *p, size_t i, const BarState *bs) {
    return jacobi(p, i, bs);
}

/* ファイルを開き、ヘッダと初期 E_J を書く */
static void out_open(Output *o, size_t n_glob, size_t n_loc, size_t i0, int rank,
                     const Particles *p, const BarState *bs0, real t_start) {
    { uint16_t one = 1; if (rank == 0 && *(unsigned char *)&one != 1)
        fprintf(stderr, "警告: ビッグエンディアン環境です。出力はリトルエンディアン前提です\n"); }
    o->n_glob = n_glob; o->n_loc = n_loc; o->i0 = i0; o->rank = rank; o->nsnap = 0;
#ifdef USE_MPI
    int rc = MPI_File_open(MPI_COMM_WORLD, OUT_FILE, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &o->fh);
    if (rc != MPI_SUCCESS) {
        if (rank == 0) fprintf(stderr, "ファイル作成失敗: %s\n", OUT_FILE);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_File_set_size(o->fh, 0);                      /* 前回の実行のファイルが残っていても切り詰める */
#else
    o->fp = fopen(OUT_FILE, "wb");
    if (!o->fp) { fprintf(stderr, "ファイル作成失敗: %s\n", OUT_FILE); exit(1); }
#endif
    o->buf = (float *)malloc((n_loc ? n_loc : 1) * sizeof(float));
    o->EJ0 = (double *)malloc((n_loc ? n_loc : 1) * sizeof(double));
    if (!o->buf || !o->EJ0) { fprintf(stderr, "メモリ確保失敗 (出力バッファ)\n"); exit(1); }

    #pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)n_loc; i++) o->EJ0[i] = (double)jacobi_i(p, (size_t)i, bs0);

    if (rank == 0) {                                  /* ヘッダ (128 byte) は rank 0 が書く */
        uint64_t hdr[HDR_WORDS];
        memset(hdr, 0, sizeof(hdr));
        memcpy(&hdr[0], OUT_MAGIC, 8);
        hdr[1] = n_glob;  hdr[2] = 0;  hdr[3] = N_FCOL;
        double meta[8] = { OMEGA_B, KMS_TO_KPCMYR, g_t_growth, BAR_EPS, BAR_SIZE, t_start, 0.0, 0.0 };
        memcpy(&hdr[4], meta, sizeof(meta));
        out_write_root(o, 0, hdr, sizeof(hdr));
    }
    out_write_all(o, HEADER_BYTES + 8ULL * i0, o->EJ0, 8 * n_loc);   /* 自分の担当位置に初期 E_J を書く */
}

/* 現在の状態を 1 スナップショットとして追記する (全プロセスが呼ぶ) */
static void out_snapshot(Output *o, const Particles *p, real t, const BarState *bs) {
    const size_t N = o->n_glob, n = o->n_loc;
    const uint64_t snap_bytes = 8ULL + (uint64_t)SNAP_PER_PART * N;
    const uint64_t base = HEADER_BYTES + 8ULL * N + o->nsnap * snap_bytes;

    if (o->rank == 0) { double td = (double)t; out_write_root(o, base, &td, sizeof(double)); }

    /* 位置 x, y, z [kpc]: float32 (列 0-2) */
    const real *pos[3] = { p->x, p->y, p->z };
    for (int c = 0; c < 3; c++) {
        const real *src = pos[c];
        float *b = (float *)o->buf;
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < (long)n; i++) b[i] = (float)src[i];
        out_write_all(o, base + 8ULL + 4ULL * N * c + 4ULL * o->i0, b, 4 * n);
    }
    /* 速度 vx, vy, vz [km/s]: float16 (OUT_VEL_HALF=1) または float32 (列 3-5) */
    const real *vel[3] = { p->vx, p->vy, p->vz };
    for (int c = 0; c < 3; c++) {
        const real *src = vel[c];
        const uint64_t off = base + 8ULL + 12ULL * N + (uint64_t)VEL_BYTES * N * c + (uint64_t)VEL_BYTES * o->i0;
#if OUT_VEL_HALF
        uint16_t *b = (uint16_t *)o->buf;
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < (long)n; i++) b[i] = f32_to_f16((float)(src[i] / KMS_TO_KPCMYR));
#else
        float *b = (float *)o->buf;
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < (long)n; i++) b[i] = (float)(src[i] / KMS_TO_KPCMYR);
#endif
        out_write_all(o, off, b, (size_t)VEL_BYTES * n);
    }
    {                                                 /* ヤコビ積分の初期値からの差: float32 (列 6) */
        float *b = (float *)o->buf;
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < (long)n; i++) b[i] = (float)(jacobi_i(p, (size_t)i, bs) - o->EJ0[i]);
        out_write_all(o, base + 8ULL + 12ULL * N + 3ULL * VEL_BYTES * N + 4ULL * o->i0, b, 4 * n);
    }

    o->nsnap++;
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);                      /* 全プロセスの書き込み完了を待ってから、スナップショット数を更新 */
#endif
    if (o->rank == 0) out_write_root(o, 16, &o->nsnap, sizeof(uint64_t));   /* 途中で止まったファイルでも読める */
#ifndef USE_MPI
    fflush(o->fp);
#endif
}

static void out_close(Output *o) {
#ifdef USE_MPI
    MPI_File_close(&o->fh);
#else
    fclose(o->fp);
#endif
    free(o->buf);
    free(o->EJ0);
}

static double wall_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

/* ---- MPI の有無を吸収する小さな関数 (MPI なしなら何もしない / そのまま返す) ---- */
static void par_abort(const char *msg) {
    fprintf(stderr, "%s\n", msg);
#ifdef USE_MPI
    MPI_Abort(MPI_COMM_WORLD, 1);
#endif
    exit(1);
}
static double par_max_d(double v) {
#ifdef USE_MPI
    double r; MPI_Allreduce(&v, &r, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD); return r;
#else
    return v;
#endif
}
static double par_min_d(double v) {
#ifdef USE_MPI
    double r; MPI_Allreduce(&v, &r, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD); return r;
#else
    return v;
#endif
}
static double par_sum_d(double v) {
#ifdef USE_MPI
    double r; MPI_Allreduce(&v, &r, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD); return r;
#else
    return v;
#endif
}
static int par_max_i(int v) {
#ifdef USE_MPI
    int r; MPI_Allreduce(&v, &r, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD); return r;
#else
    return v;
#endif
}
static void par_sum_ull(unsigned long long *v, int n) {
#ifdef USE_MPI
    MPI_Allreduce(MPI_IN_PLACE, v, n, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#else
    (void)v; (void)n;
#endif
}
static void par_barrier(void) {
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
}

/* ================= main ================= */
int main(int argc, char **argv) {
    int rank = 0, nproc = 1;
#ifdef USE_MPI
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);   /* MPI は主スレッドだけが呼ぶ */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);
#endif

    size_t Num   = (argc > 1) ? (size_t)strtoull(argv[1], NULL, 10) : 1000000;
    real t_start = 0.0;
    real t_end   = (argc > 2) ? strtod(argv[2], NULL) : 10000.0;
    uint64_t seed = (argc > 3) ? strtoull(argv[3], NULL, 10) : 1;
    int nthreads = (argc > 4) ? atoi(argv[4]) : 0;      /* 1 プロセスあたりの OpenMP スレッド数 (0 = 環境変数/全コア) */
    if (Num == 0) par_abort("粒子数は 1 以上");
#ifdef _OPENMP
    if (nthreads > 0) omp_set_num_threads(nthreads);
    nthreads = omp_get_max_threads();
#else
    nthreads = 1;
#endif

    /* --- 粒子の分割: 通し番号 [i0, i0+n_loc) をこのプロセスが担当 (n_loc は最大 1 個しか違わない) --- */
    size_t base_n = Num / (size_t)nproc, rem = Num % (size_t)nproc;
    size_t n_loc  = base_n + ((size_t)rank < rem ? 1 : 0);
    size_t i0     = (size_t)rank * base_n + ((size_t)rank < rem ? (size_t)rank : rem);

    if (rank == 0) mkdir(OUT_DIR, 0755);   /* 既に存在していてもよい */
    par_barrier();

    double wt0 = wall_time();

    /* バー成長時間: バー端 R=BAR_SIZE の円運動で BAR_GROWTH_TURNS 周 (ポテンシャルから自動計算) */
    g_t_growth = BAR_GROWTH_TURNS * 2.0 * PI_VAL / omega_circ(BAR_SIZE);

    if (R_PERI_FRAC * R_MIN_INIT < 5.0 * sqrt(SOFT2) && rank == 0)
        fprintf(stderr, "警告: R_MIN_INIT*R_PERI_FRAC がソフトニング長に近すぎます\n");

    /* --- 粒子のメモリ確保 (自分の担当分だけ) --- */
    Particles p;
    alloc_particles(&p, n_loc);
    real *dt_want = alloc_real(n_loc);

    /* --- 初期条件: 粒子ごとに乱数を初期化するので、スレッド並列にしても結果は変わらない --- */
    BarState bs0 = bar_state(t_start);
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)n_loc; i++) {
        rng_seed_particle(seed, (uint64_t)(i0 + (size_t)i));      /* 通し番号 i0+i の粒子用の乱数 */
        real R   = R_exp_disk_range(RD_INIT, R_MIN_INIT, R_MAX_INIT);   /* 面内: 指数円盤 */
        real phi = Uniform(0.0, 2.0 * PI_VAL);
        real z   = z_exp_sym(Z_SCALE, Z_MAX);                           /* 鉛直: 指数分布 (上下対称) */
        real cx = cos(phi), sx = sin(phi);
        p.x[i] = R * cx;  p.y[i] = R * sx;  p.z[i] = z;

        /* その位置 (R, z) での円速度: v_c^2 = R dPhi/dR = x ∂Phi/∂x + y ∂Phi/∂y */
        real phi0, g[3];
        axisym_pot_grad(p.x[i], p.y[i], p.z[i], &phi0, g);
        real vc2 = p.x[i] * g[0] + p.y[i] * g[1];
        real vc  = sqrt(vc2 > 0.0 ? vc2 : 0.0);
#if VEL_DISPERSION
        /* 速度分散: sigma_R(R) = sigma_ref exp(-(R-R_ref)/R_sigma) (中心では円速度の SIGMA_R_MAX_FRAC 倍が上限)
         *           sigma_phi = sigma_R * kappa/(2 Omega),  sigma_z = min(SIGMA_Z_NU_FACTOR * nu0 * Z_SCALE, sigma_R)
         * 平均回転速度 (非対称ドリフト): vbar^2 = v_c^2 - sigma_R^2 [ sigma_phi^2/sigma_R^2 - 1 + R/Rd + 2R/R_sigma ] */
        real Om   = omega_circ(R), kap = kappa_epi(R);
        real sR   = SIGMA_R_REF_KMS * KMS_TO_KPCMYR * exp(-(R - R_SIGMA_REF) / R_SIGMA_SCALE);
        if (sR > SIGMA_R_MAX_FRAC * vc) sR = SIGMA_R_MAX_FRAC * vc;
        real sphi = sR * kap / (2.0 * Om);
        real phi_t, g_t[3];                               /* 円盤面 (z->0) の鉛直振動数 nu0 [1/Myr] */
        real ze_t = (R > 0.1) ? 0.01 : 0.1 * R;
        axisym_pot_grad(R, 0.0, ze_t, &phi_t, g_t);
        real nu0  = sqrt(g_t[2] / ze_t);
        real sz   = fmin(SIGMA_Z_NU_FACTOR * nu0 * Z_SCALE, sR);   /* 厚み Z_SCALE が保たれる sigma_z (上限は sigma_R) */
        real br    = sphi * sphi / (sR * sR) - 1.0 + R / RD_INIT + 2.0 * R / R_SIGMA_SCALE;
        real vbar2 = vc * vc - sR * sR * br;
        real vmin  = VBAR_MIN_FRAC * vc;
        if (vbar2 < vmin * vmin) vbar2 = vmin * vmin;
        real vbar  = sqrt(vbar2);
        real vR   = sR * gauss_clip(VEL_CLIP);
        real vrot = vbar + sphi * gauss_clip(VEL_CLIP);   /* 回転方向 = 時計回り (L_z<0) が正 */
        p.vx[i] = vR * cx + vrot * sx;
        p.vy[i] = vR * sx - vrot * cx;
        p.vz[i] = sz * gauss_clip(VEL_CLIP);
#else
        /* 時計回り (L_z<0): パターンスピードの符号と合わせてある */
        p.vx[i] =  vc * sx;
        p.vy[i] = -vc * cx;
        p.vz[i] = (SIGMA_Z_KMS > 0.0) ? SIGMA_Z_KMS * KMS_TO_KPCMYR * gauss() : 0.0;
#endif
        real a[3];
        total_accel(p.x[i], p.y[i], p.z[i], &bs0, a);
        p.ax[i] = a[0]; p.ay[i] = a[1]; p.az[i] = a[2];

        /* 各粒子の必要な時間刻み (近点・鉛直振動を考慮) */
        dt_want[i] = desired_dt(p.x[i], p.y[i], p.z[i], p.vx[i], p.vy[i], p.vz[i]);
    }

    /* --- 時間刻みの階層化 (全プロセスで共通の H が必要 → 全粒子の最大の dt を MPI_Allreduce で求める) ---
     * H (= 最も遅い粒子の dt) を「大ステップ」とし、粒子 i は H を 2^k_i 等分した h_i = H/2^k_i で
     * 大ステップあたり 2^k_i 回積分する。 h_i <= dt_want[i] を満たす最小の k_i を選ぶ。 */
    real H_loc = 0.0;
    for (size_t i = 0; i < n_loc; i++) if (dt_want[i] > H_loc) H_loc = dt_want[i];
    real H = par_max_d(H_loc);
    size_t nsteps = (size_t)ceil((t_end - t_start) / H);
    if (nsteps == 0) nsteps = 1;
    H = (t_end - t_start) / (real)nsteps;        /* t_end にぴったり合わせる */

    unsigned long long level_count[K_MAX + 1];
    for (int k = 0; k <= K_MAX; k++) level_count[k] = 0;
    unsigned long long n_capped = 0;
    double substeps_loc = 0.0;
    int kmax_loc = 0;
    for (size_t i = 0; i < n_loc; i++) {
        int k = 0;
        real h = H;
        while (k < K_MAX && h > dt_want[i]) { h *= 0.5; k++; }
        if (h > dt_want[i]) n_capped++;
        p.lev[i] = (unsigned char)k;
        level_count[k]++;
        substeps_loc += (double)(1UL << k);
        if (k > kmax_loc) kmax_loc = k;
    }
    free(dt_want);
    par_sum_ull(level_count, K_MAX + 1);                 /* 全プロセスの合計 (表示用) */
    par_sum_ull(&n_capped, 1);
    double substeps_sum = par_sum_d(substeps_loc);
    int kmax_used = par_max_i(kmax_loc);

    const long NF = 1L << kmax_used;
    size_t out_every = (size_t)llround(OUT_DT / H);
    if (out_every < 1) out_every = 1;

    BarState *bar_tab = (BarState *)malloc((size_t)(NF + 1) * sizeof(BarState));
    if (!bar_tab) par_abort("メモリ確保失敗 (bar_tab)");

    if (rank == 0) {
        printf("粒子数 = %zu, 終了時刻 = %.1f Myr, seed = %llu\n", Num, t_end, (unsigned long long)seed);
        printf("並列: MPI プロセス %d x OpenMP スレッド %d = %d コア  (1 プロセスの担当粒子 約 %zu 個)\n",
               nproc, nthreads, nproc * nthreads, base_n);
        printf("v_c(8 kpc) = %.2f km/s (目標 230)\n", omega_circ(8.0) * 8.0 / KMS_TO_KPCMYR);
        printf("初期分布: R = %.2f〜%.1f kpc (指数円盤 Rd=%.2f), |z| < %.1f kpc (指数 hz=%.2f), 速度分散 = %s\n",
               R_MIN_INIT, R_MAX_INIT, RD_INIT, Z_MAX, Z_SCALE, VEL_DISPERSION ? "あり" : "なし(円速度のみ)");
        printf("大ステップ H = %.5f Myr, 大ステップ数 = %zu, 最小刻み = %.5f Myr, バー成長時間 = %.1f Myr\n",
               H, nsteps, H / (real)NF, g_t_growth);
        for (int k = 0; k <= kmax_used; k++)
            printf("  階層 %2d: dt = %.5f Myr, 粒子数 = %llu\n", k, H / (real)(1L << k), level_count[k]);
        printf("全粒子を最小刻みで動かす場合に比べた計算量: 1/%.1f\n", (double)Num * (double)NF / substeps_sum);
        if (n_capped > 0)
            printf("警告: %llu 粒子が K_MAX=%d でも刻みが足りません (K_MAX を増やすか R_MIN_INIT を上げてください)\n",
                   n_capped, K_MAX);
        printf("snapshot 間隔 = %zu 大ステップ (%.2f Myr)\n", out_every, out_every * H);
    }

    Output out;
    out_open(&out, Num, n_loc, i0, rank, &p, &bs0, t_start);
    out_snapshot(&out, &p, t_start, &bs0);

    if (rank == 0) printf("start leapfrog\n");

    /* --- Leapfrog (KDK)。粒子ごとに h_i = H/2^k_i で 2^k_i 回進めると、ちょうど 1 大ステップ進む。
     *     ここから先は、プロセス間の通信は (スナップショット出力時の集団書き込みを除いて) 無い。 --- */
    double t_comp = 0.0, t_io = 0.0;                     /* 計算時間と出力時間 (負荷バランスの確認用) */
    for (size_t n = 0; n < nsteps; n++) {
        double tc0 = wall_time();
        real t0 = t_start + (real)n * H;
        for (long f = 0; f <= NF; f++)
            bar_tab[f] = bar_state(t0 + H * (real)f / (real)NF);

        #pragma omp parallel for schedule(dynamic, 256)
        for (long i = 0; i < (long)n_loc; i++) {
            const int  k      = p.lev[i];
            const long nsub   = 1L << k;                 /* この粒子の大ステップあたり積分回数 */
            const real h      = H / (real)nsub;          /* この粒子の時間刻み */
            const long stride = NF >> k;                 /* 最細グリッドでの 1 サブステップの幅 */

            real x = p.x[i],  y = p.y[i],  z = p.z[i];
            real vx = p.vx[i], vy = p.vy[i], vz = p.vz[i];
            real a[3] = { p.ax[i], p.ay[i], p.az[i] };

            for (long m = 0; m < nsub; m++) {
                const BarState *bs = &bar_tab[(m + 1) * stride];   /* サブステップ終了時刻のバー状態 */
                real vxh = vx + 0.5 * h * a[0];          /* kick (半ステップ) */
                real vyh = vy + 0.5 * h * a[1];
                real vzh = vz + 0.5 * h * a[2];
                x += h * vxh;  y += h * vyh;  z += h * vzh;          /* drift */
                total_accel(x, y, z, bs, a);                         /* 新しい位置・時刻での加速度 */
                vx = vxh + 0.5 * h * a[0];               /* kick (後半) */
                vy = vyh + 0.5 * h * a[1];
                vz = vzh + 0.5 * h * a[2];
            }

            p.x[i] = x;  p.y[i] = y;  p.z[i] = z;
            p.vx[i] = vx; p.vy[i] = vy; p.vz[i] = vz;
            p.ax[i] = a[0]; p.ay[i] = a[1]; p.az[i] = a[2];
        }
        t_comp += wall_time() - tc0;

        if ((n + 1) % out_every == 0 || n + 1 == nsteps) {
            double ti0 = wall_time();
            real t_new = t0 + H;
            out_snapshot(&out, &p, t_new, &bar_tab[NF]);
            t_io += wall_time() - ti0;
            if (rank == 0) {
                printf("time : %.2f Myr  (snapshot %llu)\n", t_new, (unsigned long long)(out.nsnap - 1));
                fflush(stdout);
            }
        }
    }

    /* --- 終了処理と負荷バランスの表示 --- */
    double c_max = par_max_d(t_comp), c_min = par_min_d(t_comp), c_avg = par_sum_d(t_comp) / nproc;
    double wt_total = par_max_d(wall_time() - wt0);
    if (rank == 0) {
        printf("finish leapfrog\n");
        printf("growth time = %.2f Myr\n", g_t_growth);
        printf("snapshots: %llu, file: %s (%.1f MB)\n", (unsigned long long)out.nsnap, OUT_FILE,
               (128.0 + 8.0 * Num + (double)out.nsnap * (8.0 + (double)SNAP_PER_PART * Num)) / 1e6);
        printf("計算時間: 最大 %.2f s / 平均 %.2f s / 最小 %.2f s  (最大/平均 = %.3f が 1 に近いほど負荷が均等)\n",
               c_max, c_avg, c_min, c_avg > 0 ? c_max / c_avg : 1.0);
        printf("出力時間 (rank 0): %.2f s\n", t_io);
        printf("time: %.2f s\n", wt_total);
    }

    out_close(&out);
    free(bar_tab);
    free_particles(&p);
#ifdef USE_MPI
    MPI_Finalize();
#endif
    return 0;
}
