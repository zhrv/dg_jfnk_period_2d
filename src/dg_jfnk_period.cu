#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cassert>
#include "cnpy.h"
#include <cuda.h>

typedef double  real_t;
typedef int     int_t;

#define EPS             1.e-12
#define EPS_J           1.e-6

#define M_E             2.7182818284590452354    /* e */
#define M_LOG2E         1.4426950408889634074    /* log_2 e */
#define M_LOG10E        0.43429448190325182765    /* log_10 e */
#define M_LN2           0.69314718055994530942    /* log_e 2 */
#define M_LN10          2.30258509299404568402    /* log_e 10 */
#define M_PI            3.14159265358979323846    /* pi */
#define M_PI_2          1.57079632679489661923    /* pi/2 */
#define M_PI_4          0.78539816339744830962    /* pi/4 */
#define M_1_PI          0.31830988618379067154    /* 1/pi */
#define M_2_PI          0.63661977236758134308    /* 2/pi */
#define M_2_SQRTPI      1.12837916709551257390    /* 2/sqrt(pi) */
#define M_SQRT2         1.41421356237309504880    /* sqrt(2) */
#define M_SQRT1_2       0.70710678118654752440    /* 1/sqrt(2) */

// #define __ALLOC_2D(VAR, TYPE, N_SIZE) {{{  (VAR) = new TYPE*[NX]; for (int_t i = 0; i < (NX); i++) {(VAR)[i] = new TYPE[NY];}  }}}
// #define __FREE_2D(VAR, TYPE, N_SIZE)  {{{  for (int_t i = 0; i < (NX); i++) {delete[] (VAR)[i];} delete[] (VAR);               }}}
// #define ALLOC_2D(VAR, TYPE, N_SIZE) {{{  TYPE* tmp = new TYPE[NX*NY]; (VAR) = new TYPE*[NX]; for (int_t i = 0; i < (NX); i++) {(VAR)[i] = &(tmp[i*NY]);}  tmp = NULL; }}}
// #define FREE_2D(VAR, TYPE, N_SIZE)  {{{  TYPE* tmp = (VAR)[0]; delete[] (VAR); delete tmp;              }}}
#define MAX(X,Y) ((X)>(Y)?(X):(Y))
#define MIN(X,Y) ((X)<(Y)?(X):(Y))
#define SQR(X) ((X)*(X))
#define VEC_MAG(X, Y) (SQR(X)+SQR(Y))

#define NORM_DBL(X) ((fabs(X) <= EPS) ? 0.0 : (X))

#define F_COUNT      3
#define FLD_COUNT    5
#define	FILE_OUT	 1000
#define	LOG_OUT	     100
#define L            1.0
#define	NX			 128
#define	NY			 256
#define	NXG			 (NX+2)
#define	NYG			 (NY+2)

#define	XMIN	     0.0
#define	XMAX		 L
#define	YMIN		 0.0
#define	YMAX		 (2.0*L)
#define	HX			 ((XMAX-XMIN)/NX)
#define	HY			 ((YMAX-YMIN)/NY)

constexpr int_t N_SIZE   =    (NXG*NYG);




// #define	GAM			 (1.4)
// #define	AGAM		 (GAM-1.)
#define	TMAX		 1.e+2


#define CFL          0.5
#define	TAU			 1.0e-4


// #define	GAM1    1.4
// #define	GAM2    1.094
#define	R_GAS   8.314472
#define	ML1     (R_GAS*0.5)
#define	ML2     (R_GAS*0.5)
#define	CP1     5.
#define	CP2     5.


#define R1  1.0
#define R2  2.0
#define U1  0.1
#define U2 -0.1
#define P1  2.5
#define P2  2.5

// #define NL      10
// #define A0      0.0005
// #define L       0.025

#define DR_RO   1.
#define A       0.05
#define SIGMA   0.2
#define Y1      0.5
#define Y2      1.5
#define P0      10.
#define Av      0.01
#define U_FLOW  1.


// #define VISC
#define Re          1.e+5
#define VISC_LMBD   0.0
#define VISC_MU     ((L*2.0*U_FLOW)/Re)

#define FLUX_HLLC



// #define CUDA_GRID_2D

#ifdef CUDA_GRID_2D

#define BLOCK_SIZE      16

dim3 threads(BLOCK_SIZE, BLOCK_SIZE);
dim3 grid(NXG / threads.x + 2, NYG / threads.y + 2);

#define CUDA_DEFINE_INDEXES(i, j, idx) \
    int_t i = blockDim.x * blockIdx.x + threadIdx.x;  \
    int_t j = blockDim.y * blockIdx.y + threadIdx.y;  \
    int_t idx = get_idx(i, j); 

#else

// TODO !!!!!!

#define BLOCK_SIZE      256

const int_t threads = BLOCK_SIZE;
const int_t grid = N_SIZE / threads + 2;

#define CUDA_DEFINE_INDEXES(i, j, idx)  \
    int_t idx = blockDim.x * blockIdx.x + threadIdx.x;\
    int_t i = idx / NYG; \
    int_t j = idx % NYG; 

#endif

#define CUDA_LOOP(i, j, idx) if (1 <= i && i <= NX && 1 <= j && j <= NY)

__forceinline__
__host__
__device__
int_t get_idx(int_t i, int_t j) {
    return i * NYG + j;
}



struct fields_t {
	real_t ro[F_COUNT];
	real_t ru[F_COUNT];
	real_t rv[F_COUNT];
	real_t re[F_COUNT];
	real_t rc[F_COUNT];
};

struct tensor_t {
    real_t xx[F_COUNT];
    real_t xy[F_COUNT];
    real_t yy[F_COUNT];
};

struct tau_t {
    real_t xx, yy, xy;
};

#define ZERO_FLD(FLD) { \
    for (int_t k = 0; k < F_COUNT; k++) { \
        FLD.ro[k] = 0.; \
        FLD.ru[k] = 0.; \
        FLD.rv[k] = 0.; \
        FLD.re[k] = 0.; \
        FLD.rc[k] = 0.; \
    } \
}

#define ZERO_TNZ(T) { \
    for (int_t k = 0; k < F_COUNT; k++) { \
        T.xx[k] = 0.; \
        T.xy[k] = 0.; \
        T.yy[k] = 0.; \
    } \
}

struct prim_t {
    real_t r, p, u, v, e, E, c, gam;
};

struct cons_t {
    real_t ro, ru, rv, re, rc;
};

struct cell_t {
    real_t lo[2];
    real_t c[2];
    real_t hi[2];
    real_t gpv[4][2]; // area
    real_t gwv[4];
    real_t gpl[2][2]; // left edge
    real_t gwl[2];
    real_t gpb[2][2]; // bottom edge;
    real_t gwb[2];
    real_t a[F_COUNT][F_COUNT];
    real_t a_inv[F_COUNT][F_COUNT];
};

__forceinline__ void _checkErr(cudaError cuda_err, int_t _line, std::string _file) {
    if (cuda_err != cudaSuccess) {
        printf("ERROR (file: %s, line: %d): %s \n",
               _file.c_str(), _line, cudaGetErrorString(cuda_err));
        abort();
    }
}

#define checkErr(f) _checkErr( f, __LINE__, __FILE__)


template<typename T>
T *malloc_on_host(int_t n) {
    return new T[n];
}

template<typename T>
T *malloc_on_device(int_t nx) {
    T *res_d;
    cudaMalloc(&res_d, sizeof(T) * nx);
    checkErr(cudaGetLastError());
    return res_d;
}


template<typename T>
void copy_device_to_host(T *dest, T *src, int_t n = N_SIZE) {
    cudaMemcpy(dest, src, sizeof(T) * n, cudaMemcpyDeviceToHost);
    checkErr(cudaGetLastError());
}


template<typename T>
void copy_host_to_device(T *dest, T *src, int_t n = N_SIZE) {
    cudaMemcpy(dest, src, sizeof(T) * n, cudaMemcpyDeviceToHost);
    checkErr(cudaGetLastError());
}


template<typename T>
void copy_device_to_device(T *dest, T *src, int_t n = N_SIZE) {
    cudaMemcpy(dest, src, sizeof(T) * n, cudaMemcpyDeviceToHost);
    checkErr(cudaGetLastError());
}



__forceinline__
__device__
__host__
real_t get_gam(real_t c) {
    real_t ml_ = c / ML1 + (1 - c) / ML2;
    real_t cp_ = c * CP1 + (1 - c) * CP2;
    real_t cv_ = cp_-R_GAS*ml_;
    return cp_ / cv_;
}


struct data_t {
    struct {
        fields_t*  fld;
        fields_t*  fld_dg_stash;
        fields_t*  fld_dg_res;
        fields_t*  fld_old;
        fields_t*  fld_int;

        fields_t*  fld_tmp1;
        fields_t*  fld_tmp2;
        fields_t*  fld_tmp3;

        cell_t*    cells;
        cons_t*    lim_psi;
        prim_t*    prim;
        fields_t*  flx_xl;
        fields_t*  flx_xr;
        fields_t*  flx_yl;
        fields_t*  flx_yr;

        tensor_t*  tau;
        tensor_t*  tau_int;
        tensor_t*  tau_xl;
        tensor_t*  tau_xr;
        tensor_t*  tau_yl;
        tensor_t*  tau_yr;

        real_t*  arr_fld;
        real_t*  arr_fld_old;
        real_t*  arr_fld_tmp1;
        real_t*  arr_fld_tmp2;
        real_t*  arr_fld_tmp3;


    } d;
    struct {
        fields_t*  fld;
        prim_t*    prim;
        cell_t*    cells;
    } h;
    struct {
        real_t hx, hy;
        real_t hx2, hy2;
        real_t hx_pow2, hy_pow2;
        real_t tau;
        int_t  nfile;
        real_t t;
        int_t  istep;
    } g;

    data_t() {
        alloc();
        init_g();
    }

    void alloc() {
        h.fld   = malloc_on_host<fields_t>(N_SIZE);
        h.prim  = malloc_on_host<prim_t>(N_SIZE);
        h.cells = malloc_on_host<cell_t>(N_SIZE);

        d.fld           = malloc_on_device<fields_t>(N_SIZE);
        d.fld_old       = malloc_on_device<fields_t>(N_SIZE);
        d.fld_dg_stash  = malloc_on_device<fields_t>(N_SIZE);
        d.fld_dg_res    = malloc_on_device<fields_t>(N_SIZE);

        d.fld_tmp1      = malloc_on_device<fields_t>(N_SIZE);
        d.fld_tmp2      = malloc_on_device<fields_t>(N_SIZE);
        d.fld_tmp3      = malloc_on_device<fields_t>(N_SIZE);


        d.arr_fld       = (real_t*)d.fld;
        d.arr_fld_old   = (real_t*)d.fld_old;
        d.arr_fld_tmp1  = (real_t*)d.fld_tmp1;
        d.arr_fld_tmp2  = (real_t*)d.fld_tmp2;
        d.arr_fld_tmp3  = (real_t*)d.fld_tmp3;

        d.fld_int   = malloc_on_device<fields_t>(N_SIZE);
        d.cells     = malloc_on_device<cell_t>(N_SIZE);

        d.flx_xl = malloc_on_device<fields_t>(N_SIZE);
        d.flx_xr = malloc_on_device<fields_t>(N_SIZE);
        d.flx_yl = malloc_on_device<fields_t>(N_SIZE);
        d.flx_yr = malloc_on_device<fields_t>(N_SIZE);

        d.lim_psi = malloc_on_device<cons_t>(N_SIZE);
        d.prim = malloc_on_device<prim_t>(N_SIZE);

        d.tau = malloc_on_device<tensor_t>(N_SIZE);
        d.tau_int = malloc_on_device<tensor_t>(N_SIZE);
        d.tau_xl = malloc_on_device<tensor_t>(N_SIZE);
        d.tau_xr = malloc_on_device<tensor_t>(N_SIZE);
        d.tau_yl = malloc_on_device<tensor_t>(N_SIZE);
        d.tau_yr = malloc_on_device<tensor_t>(N_SIZE);

    }

    void init_g() {
        g.istep = 0;
        g.t = 0.;
        g.hx = (XMAX - XMIN) / NX;
        g.hy = (YMAX - YMIN) / NY;
        g.hx2 = 2. * g.hx;
        g.hy2 = 2. * g.hy;
        g.hx_pow2 = g.hx * g.hx;
        g.hy_pow2 = g.hy * g.hy;
        g.nfile = 0;
    }

    void copy_prim_to_host() {
        copy_device_to_host(h.prim, d.prim, N_SIZE);
    }

    void copy_fld_to_host() {
        copy_device_to_host(h.fld, d.fld, N_SIZE);
    }

    void copy_coord_to_host() {
        copy_device_to_host(h.cells, d.cells, N_SIZE);
    }

    void copy_to_old() {
        copy_device_to_device(d.fld_old, d.fld, N_SIZE);
    }

};


real_t prim_r[NX][NY];
real_t prim_u[NX][NY];
real_t prim_v[NX][NY];
real_t prim_p[NX][NY];
real_t prim_e[NX][NY];
real_t prim_E[NX][NY];
real_t prim_c[NX][NY];


real_t fld_ro[NX][NY][F_COUNT];
real_t fld_ru[NX][NY][F_COUNT];
real_t fld_rv[NX][NY][F_COUNT];
real_t fld_re[NX][NY][F_COUNT];
real_t fld_rc[NX][NY][F_COUNT];



data_t data;




__device__
real_t sign(real_t x) {
    if (x < 0.) {
        return -1.;
    } else if (x > 0.) {
        return 1.;
    } else {
        return 0.;
    }
}


__device__
real_t minmod(real_t x, real_t y) {
    if (sign(x) != sign(y)) return 0.;
    return sign(x) * (fabs(x) < fabs(y) ? fabs(x) : fabs(y));
}





__host__
void	save	(data_t *d);


char str[1024];

__device__
real_t get_f(data_t d, int_t k, int_t i, int_t j, real_t x, real_t y)
{
    int_t idx = get_idx(i, j);
    switch (k) {
        case 0:
            return 1.;
        case 1:
            return (x-d.d.cells[idx].c[0])/HX;
        case 2:
            return (y-d.d.cells[idx].c[1])/HY;
        default:
            assert(k < F_COUNT);
    }
    return 0;
}


__device__
real_t get_df_dx(data_t d, int_t k, int_t i, int_t j, real_t x, real_t y)
{
    switch (k) {
        case 0:
            return 0.;
        case 1:
            return 1./HX;
        case 2:
            return 0.;
        default:
            assert(k < F_COUNT);
    }
    return 0;
}


__device__
real_t get_df_dy(data_t d, int_t k, int_t i, int_t j, real_t x, real_t y)
{
    switch (k) {
        case 0:
            return 0.;
        case 1:
            return 0.;
        case 2:
            return 1./HY;
        default:
            assert(k < F_COUNT);
    }
    return 0;
}


__device__
void get_cons(data_t d, int_t i, int_t j, real_t x, real_t y, cons_t *cons)
{
    int_t idx = get_idx(i, j);
    cons->ro = 0.;
    cons->ru = 0.;
    cons->rv = 0.;
    cons->re = 0.;
    cons->rc = 0.;
    for (int_t k = 0; k < F_COUNT; k++) {
        cons->ro += get_f(d, k, i, j, x, y)*d.d.fld[idx].ro[k];
        cons->ru += get_f(d, k, i, j, x, y)*d.d.fld[idx].ru[k];
        cons->rv += get_f(d, k, i, j, x, y)*d.d.fld[idx].rv[k];
        cons->re += get_f(d, k, i, j, x, y)*d.d.fld[idx].re[k];
        cons->rc += get_f(d, k, i, j, x, y)*d.d.fld[idx].rc[k];
    }
}


__device__
void get_tau(data_t d, int_t i, int_t j, real_t x, real_t y, tau_t *tau)
{
    int_t idx = get_idx(i, j);
    tau->xx = 0.;
    tau->yy = 0.;
    tau->xy = 0.;
    for (int_t k = 0; k < F_COUNT; k++) {
        tau->xx += get_f(d, k, i, j, x, y)*d.d.tau[idx].xx[k];
        tau->yy += get_f(d, k, i, j, x, y)*d.d.tau[idx].yy[k];
        tau->xy += get_f(d, k, i, j, x, y)*d.d.tau[idx].xy[k];
    }
}


__device__
__host__
void cons_to_prim(cons_t cons, prim_t *prim)
{
    prim->r = cons.ro;
    prim->u = cons.ru/cons.ro;
    prim->v = cons.rv/cons.ro;
    prim->E = cons.re/cons.ro;
    prim->c = cons.rc/cons.ro;
    prim->gam = get_gam(prim->c);
    prim->e = prim->E-VEC_MAG(prim->u, prim->v)*0.5;
    prim->p = prim->e*prim->r*(prim->gam-1.);
}


__device__
void get_prim(data_t d, int_t i, int_t j, real_t x, real_t y, prim_t *prim)
{
    cons_t cons;
//    x = cells[idx].c[0];
//    y = cells[idx].c[1];
    get_cons(d, i, j, x, y, &cons);
    cons_to_prim(cons, prim);
}

__device__
__host__
void matr_inv(real_t a[F_COUNT][F_COUNT], real_t am[F_COUNT][F_COUNT])
{
    real_t detA = a[0][0] * a[1][1] * a[2][2] + a[1][0] * a[2][1] * a[0][2] + a[0][1] * a[1][2] * a[2][0]
                  - a[2][0] * a[1][1] * a[0][2] - a[1][0] * a[0][1] * a[2][2] - a[0][0] * a[2][1] * a[1][2];
    real_t m[3][3];
    m[0][0] = a[1][1] * a[2][2] - a[2][1] * a[1][2];
    m[0][1] = a[2][0] * a[1][2] - a[1][0] * a[2][2];
    m[0][2] = a[1][0] * a[2][1] - a[2][0] * a[1][1];
    m[1][0] = a[2][1] * a[0][2] - a[0][1] * a[2][2];
    m[1][1] = a[0][0] * a[2][2] - a[2][0] * a[0][2];
    m[1][2] = a[2][0] * a[0][1] - a[0][0] * a[2][1];
    m[2][0] = a[0][1] * a[1][2] - a[1][1] * a[0][2];
    m[2][1] = a[1][0] * a[0][2] - a[0][0] * a[1][2];
    m[2][2] = a[0][0] * a[1][1] - a[1][0] * a[0][1];

    am[0][0] = m[0][0] / detA;
    am[0][1] = m[1][0] / detA;
    am[0][2] = m[2][0] / detA;
    am[1][0] = m[0][1] / detA;
    am[1][1] = m[1][1] / detA;
    am[1][2] = m[2][1] / detA;
    am[2][0] = m[0][2] / detA;
    am[2][1] = m[1][2] / detA;
    am[2][2] = m[2][2] / detA;
}


__forceinline__
__device__
void copy_cell(cell_t *c_dest, cell_t *c_src) {
        c_dest->lo[0] = c_src->lo[0];
        c_dest->lo[1] = c_src->lo[1];
        c_dest->hi[0] = c_src->hi[0];
        c_dest->hi[1] = c_src->hi[1];
        c_dest->c[0]  = c_src->c[0];
        c_dest->c[1]  = c_src->c[1];

        for (int_t k = 0; k < 4; k++) {
            c_dest->gpv[k][0] = c_src->gpv[k][0];
            c_dest->gpv[k][1] = c_src->gpv[k][1];
            c_dest->gwv[k]    = c_src->gwv[k];
        }
        for (int_t k = 0; k < 2; k++) {
            c_dest->gpl[k][0] = c_src->gpl[k][0];
            c_dest->gpl[k][1] = c_src->gpl[k][1];
            c_dest->gwl[k]    = c_src->gwl[k];

            c_dest->gpb[k][0] = c_src->gpb[k][0];
            c_dest->gpb[k][1] = c_src->gpb[k][1];
            c_dest->gwb[k]    = c_src->gwb[k];
        }

        for (int_t fi = 0; fi < F_COUNT; fi++) {
            for (int_t fj = 0; fj < F_COUNT; fj++) {
                c_dest->a_inv[fi][fj] = c_src->a_inv[fi][fj];
            }
        }
}


__global__
void krnl_calc_geom(data_t d)
{
    CUDA_DEFINE_INDEXES(i, j, idx); 
    const real_t SQRT3 = 1./sqrt(3.0);
    const real_t GP[4][2] = {
            { -SQRT3, -SQRT3 },
            {  SQRT3, -SQRT3 },
            { -SQRT3,  SQRT3 },
            {  SQRT3,  SQRT3 }
    };
    CUDA_LOOP(i, j, idx) {
        cell_t& c = d.d.cells[idx];
        c.lo[0] = XMIN+(i-1)*HX;
        c.lo[1] = YMIN+(j-1)*HY;
        c.hi[0] = c.lo[0]+HX;
        c.hi[1] = c.lo[1]+HY;
        c.c[0]  = c.lo[0]+0.5*HX;
        c.c[1]  = c.lo[1]+0.5*HY;

        for (int_t k = 0; k < 4; k++) {
            c.gpv[k][0] = c.c[0]+HX*GP[k][0]*0.5;
            c.gpv[k][1] = c.c[1]+HY*GP[k][1]*0.5;
            c.gwv[k] = HX*HY*0.25;
        }
        for (int_t k = 0; k < 2; k++) {
            c.gpl[k][0] = c.lo[0];
            c.gpl[k][1] = c.c[1]+HY*GP[k][0]*0.5;
            c.gwl[k] = 0.5*HY;

            c.gpb[k][0] = c.c[0]+HX*GP[k][0]*0.5;
            c.gpb[k][1] = c.lo[1];
            c.gwb[k] = 0.5*HX;
        }

        for (int_t fi = 0; fi < F_COUNT; fi++) {
            for (int_t fj = 0; fj < F_COUNT; fj++) {
                c.a[fi][fj] = 0.;
                for (int_t k = 0; k < 4; k++) {
                    c.a[fi][fj] += (c.gwv[k]*get_f(d, fi, i, j, c.gpv[k][0], c.gpv[k][1])*get_f(d, fj, i, j, c.gpv[k][0], c.gpv[k][1]));
                }
            }
        }
        matr_inv(c.a, c.a_inv);
    }
}

__global__
void krnl_bnd_geom(data_t d) {
    CUDA_DEFINE_INDEXES(i, j, idx); 
    if (i  == 0 && 1 <= j && j <= NY) {
        copy_cell(&(d.d.cells[get_idx(0, j)]), &(d.d.cells[get_idx(NX, j)]));
        copy_cell(&(d.d.cells[get_idx(NX+1, j)]), &(d.d.cells[get_idx(1, j)]));
    }
    if (j  == 0 && 1 <= i && i <= NX) {
        copy_cell(&(d.d.cells[get_idx(i, 0)]), &(d.d.cells[get_idx(i, NY)]));
        copy_cell(&(d.d.cells[get_idx(i, NY+1)]), &(d.d.cells[get_idx(i, 1)]));
    }
}

__global__
void krnl_initial_cond(data_t d) {
    CUDA_DEFINE_INDEXES(i, j, idx); 
    CUDA_LOOP(i, j, idx) {
        real_t r, u, v, p, E, c;
        real_t x = d.d.cells[idx].c[0];
        real_t y = d.d.cells[idx].c[1];

        r = 1.+DR_RO*0.5*(tanh((y-Y1)/A)-tanh((y-Y2)/A));
        p = P0;
        u = U_FLOW*(tanh((y-Y1)/A)-tanh((y-Y2)/A)-1.);
        v = Av*sin(2.*M_PI*x)*(exp(-SQR((y-Y1)/SIGMA))-exp(-SQR((y-Y2)/SIGMA)));
        c = 0.5*(tanh((y-Y2)/A)-tanh((y-Y1)/A)+2.);
        E = p/(r*(get_gam(c)-1.0))+0.5*(u*u+v*v);

        fields_t &fld = d.d.fld[idx];
        fld.ro[0] = r;
        fld.ru[0] = r*u;
        fld.rv[0] = r*v;
        fld.re[0] = r*E;
        fld.rc[0] = r*c;
        for (int_t k = 1; k < F_COUNT; k++) {
            fld.ro[k] = 0.;
            fld.ru[k] = 0.;
            fld.rv[k] = 0.;
            fld.re[k] = 0.;
            fld.rc[k] = 0.;
        }
    }
}


__host__
void init(data_t *d)
{
    krnl_calc_geom<<<grid, threads>>>(*d);
    krnl_bnd_geom<<<grid, threads>>>(*d);
    srand(1156);
    // начальные данные
    krnl_initial_cond<<<grid, threads>>>(*d);
    d->g.nfile = 0;
    d->g.t = 0.0;
    d->g.istep = 0;
}

__device__
void matr_vect_mult(real_t a[F_COUNT][F_COUNT], real_t b[F_COUNT], real_t result[F_COUNT])
{
    for (int_t i = 0; i < F_COUNT; i++) {
        result[i] = 0.;
        for (int_t j = 0; j < F_COUNT; j++) {
            result[i] += a[i][j]*b[j];
        }
    }
}


void done()
{
    // FREE_2D(fld,     fields_t, N_SIZE);
    // FREE_2D(fld_old, fields_t, N_SIZE);
    // FREE_2D(fld_int, fields_t, N_SIZE);
    // FREE_2D(cells,   cell_t,   N_SIZE);
    // FREE_2D(lim_psi, cons_t,   N_SIZE);
}

__global__
void krnl_zero_int(data_t d)
{
    CUDA_DEFINE_INDEXES(i, j, idx); 
    CUDA_LOOP(i, j, idx) {
        ZERO_FLD(d.d.fld_int[idx]);
    }
}

__global__
void krnl_krnl_zero_int(data_t d)
{
    CUDA_DEFINE_INDEXES(i, j, idx); 
    CUDA_LOOP(i, j, idx) {
        ZERO_TNZ(d.d.tau_int[idx]);
    }
}

__host__
void copy_to_old(data_t d)
{
    d.copy_to_old();
}


#define F_HLLC_U(UK, FK, SK, SS, PK, RK, VK) (((SS)*((SK)*(UK)-(FK)) + (SK)*( (PK)+(RK)*((SK)-(VK))*((SS)-(VK)) )) / ((SK)-(SS)))
#define F_HLLC_V(UK, FK, SK, SS, PK, RK, VK) (((SS)*((SK)*(UK)-(FK))) / ((SK)-(SS)))
#define F_HLLC_E(UK, FK, SK, SS, PK, RK, VK) (((SS)*((SK)*(UK)-(FK)) + (SK)*( (PK)+(RK)*((SK)-(VK))*((SS)-(VK)) )*(SS)) / ((SK)-(SS)))

__device__
void calc_flux_hllc(
        real_t rl, real_t pl, real_t ul, real_t vl, real_t cl,
        real_t rr, real_t pr, real_t ur, real_t vr, real_t cr,
        real_t &qr, real_t &qu, real_t &qv, real_t &qe, real_t &qc) {
    real_t sl, sr, p_star, s_star, p_pvrs, _ql, _qr, tmp, e_tot_l, e_tot_r, czl, czr;

    real_t gam_l = get_gam(cl);
    real_t gam_r = get_gam(cr);

    e_tot_l = pl / rl / (gam_l - 1.) + 0.5 * (ul * ul + vl * vl);
    e_tot_r = pr / rr / (gam_r - 1.) + 0.5 * (ur * ur + vr * vr);

    czl = sqrt(gam_l * pl / rl);
    czr = sqrt(gam_r * pr / rr);

    p_pvrs = 0.5 * (pl + pr) - 0.5 * (ur - ul) * 0.25 * (rl + rr) * (czl + czr);
    p_star = (p_pvrs > 0.) ? p_pvrs : 0.;

    _ql = (p_star <= pl) ? 1 : sqrt(1. + (gam_l + 1.) * (p_star / pl - 1.) / (2. * gam_l));
    _qr = (p_star <= pr) ? 1 : sqrt(1. + (gam_r + 1.) * (p_star / pr - 1.) / (2. * gam_r));

    sl = ul - czl * _ql;
    sr = ur + czr * _qr;

    if (sl > sr) {
        tmp = sl;
        sl = sr;
        sr = tmp;
    }

    s_star = pr - pl;
    s_star += rl * ul * (sl - ul);
    s_star -= rr * ur * (sr - ur);
    s_star /= (rl * (sl - ul) - rr * (sr - ur));

    if (s_star < sl) s_star = sl;
    if (s_star > sr) s_star = sr;


    if (!((sl <= s_star) && (s_star <= sr))) {
//        amrex::Print() << "HLLC: inequality SL <= S* <= SR is FALSE." << "\n";
//        abort();
        return;
    }

    if (sl >= 0.) {
        qr = rl * ul;
        qu = rl * ul * ul + pl;
        qv = rl * vl * ul;
        qe = (rl * e_tot_l + pl) * ul;
        qc = rl * ul * cl;
    } else if (sr <= 0.) {
        qr = rr * ur;
        qu = rr * ur * ur + pr;
        qv = rr * vr * ur;
        qe = (rr * e_tot_r + pr) * ur;
        qc = rr * ur * cr;
    } else {
        if (s_star >= 0) {
            qr = F_HLLC_V(rl, rl * ul, sl, s_star, pl, rl, ul);
            qu = F_HLLC_U(rl * ul, rl * ul * ul + pl, sl, s_star, pl, rl, ul);
            qv = F_HLLC_V(rl * vl, rl * ul * vl, sl, s_star, pl, rl, ul);
            qe = F_HLLC_E(rl * e_tot_l, (rl * e_tot_l + pl) * ul, sl, s_star, pl, rl, ul);
            qc = F_HLLC_V(rl * cl, rl * cl * ul, sl, s_star, pl, rl, ul);
        } else {
            qr = F_HLLC_V(rr, rr * ur, sr, s_star, pr, rr, ur);
            qu = F_HLLC_U(rr * ur, rr * ur * ur + pr, sr, s_star, pr, rr, ur);
            qv = F_HLLC_V(rr * vr, rr * ur * vr, sr, s_star, pr, rr, ur);
            qe = F_HLLC_E(rr * e_tot_r, (rr * e_tot_r + pr) * ur, sr, s_star, pr, rr, ur);
            qc = F_HLLC_V(rr * cr, rr * cr * ur, sr, s_star, pr, rr, ur);
        }
    }
}




/**
 *  <<<<<<<<<<<<<<<   GRAD
 */


__global__
void fill_grad_boundary(tensor_t **tnz) {
    CUDA_DEFINE_INDEXES(i, j, idx); 
    if (i == 0 && 1 <= j && j <= NY) {
        for (int_t k = 0; k < F_COUNT; k++) {
            tnz[0][j].xx[k]    = tnz[NX][j].xx[k];
            tnz[0][j].xy[k]    = tnz[NX][j].xy[k];
            tnz[0][j].yy[k]    = tnz[NX][j].yy[k];

            tnz[NX+1][j].xx[k] =  tnz[1][j].xx[k];
            tnz[NX+1][j].xy[k] =  tnz[1][j].xy[k];
            tnz[NX+1][j].yy[k] =  tnz[1][j].yy[k];
        }
    }
    if (1 <= i && i <= NX && j == 0) {
        for (int_t k = 0; k < F_COUNT; k++) {
            tnz[i][0].xx[k]    =  tnz[i][NY].xx[k];
            tnz[i][0].xy[k]    =  tnz[i][NY].xy[k];
            tnz[i][0].yy[k]    =  tnz[i][NY].yy[k];

            tnz[i][NY+1].xx[k] =  tnz[i][1].xx[k];
            tnz[i][NY+1].xy[k] =  tnz[i][1].xy[k];
            tnz[i][NY+1].yy[k] =  tnz[i][1].yy[k];
        }
    }
}


__global__
void calc_grad_volume_int(data_t d)
{
    CUDA_DEFINE_INDEXES(i, j, idx); 
    CUDA_LOOP(i, j, idx) {
        prim_t p;
        real_t lp, lm, df_dx, df_dy;
        cell_t& c = d.d.cells[idx];
        for (int_t k = 0; k < 4; k++) {
            get_prim(d, i, j, c.gpv[k][0], c.gpv[k][1], &p);

            lp = (VISC_LMBD+4.*VISC_MU/3.);
            lm = (VISC_LMBD-2.*VISC_MU/3.);

            for (int_t fn = 0; fn < F_COUNT; fn++) {
                df_dx = get_df_dx(d, fn, i, j, c.gpv[k][0], c.gpv[k][1]) * c.gwv[k];
                df_dy = get_df_dy(d, fn, i, j, c.gpv[k][0], c.gpv[k][1]) * c.gwv[k];

                d.d.tau_int[idx].xx[fn] -= lp*p.u*df_dx+lm*p.v*df_dy;
                d.d.tau_int[idx].yy[fn] -= lm*p.u*df_dx+lp*p.v*df_dy;
                d.d.tau_int[idx].xy[fn] -= VISC_MU*(p.u*df_dy+p.v*df_dx);
            }
        }
    }
}

__global__
void calc_grad_surface_flx(data_t d)
{
    CUDA_DEFINE_INDEXES(i, j, idx); 

    real_t mu = VISC_MU;
    real_t lp = (VISC_LMBD+4.*mu/3.);
    real_t lm = (VISC_LMBD-2.*mu/3.);

    // X direction
    {
        if (1 <= i && i <= NX+1 && 1 <= j && j <= NY) {
            tensor_t &il = d.d.tau_xl[get_idx(i-1, j)];
            tensor_t &ir = d.d.tau_xr[idx];
            ZERO_TNZ(ir); //memset(&ir, 0, sizeof(fields_t)); //todo
            ZERO_TNZ(il); //memset(&il, 0, sizeof(fields_t));
            for (int_t k = 0; k < 2; k++) {
                prim_t pl, pr;
                real_t xl = d.d.cells[get_idx(i-1, j)].gpl[k][0]+HX;
                real_t yl = d.d.cells[get_idx(i-1, j)].gpl[k][1];
                real_t xr = d.d.cells[idx].gpl[k][0];
                real_t yr = d.d.cells[idx].gpl[k][1];
                real_t gw = d.d.cells[idx].gwl[k];
                get_prim(d, i-1, j, xl, yl, &pl);
                get_prim(d, i,   j, xr, yr, &pr);
                real_t fu = (pl.u+pr.u)*0.5;
                real_t fv = (pl.v+pr.v)*0.5;
                for (int_t fn = 0; fn < F_COUNT; fn++) {
                    real_t fl = get_f(d, fn, i-1, j, xl, yl) * gw;
                    il.xx[fn] += lp*fu*fl;
                    il.yy[fn] += lm*fu*fl;
                    il.xy[fn] += mu*fv*fl;
                    real_t fr = get_f(d, fn, i,   j, xr, yr) * gw;
                    ir.xx[fn] += lp*fu*fr;
                    ir.yy[fn] += lm*fu*fr;
                    ir.xy[fn] += mu*fv*fr;
                }
            }
        }

    }
    __syncthreads();
    
    // Y direction
    {
        if (1 <= i && i <= NX && 1 <= j && j <= NY+1) {
            tensor_t &il = d.d.tau_yl[get_idx(i, j-1)];
            tensor_t &ir = d.d.tau_yr[idx];
            ZERO_TNZ(ir); //memset(&ir, 0, sizeof(fields_t));
            ZERO_TNZ(il); //memset(&il, 0, sizeof(fields_t));
            for (int_t k = 0; k < 2; k++) {
                prim_t pl, pr;
                real_t xl  = d.d.cells[get_idx(i, j-1)].gpb[k][0];
                real_t yl  = d.d.cells[get_idx(i, j-1)].gpb[k][1]+HY;
                real_t xr  = d.d.cells[idx].gpb[k][0];
                real_t yr  = d.d.cells[idx].gpb[k][1];
                real_t gw = d.d.cells[idx].gwb[k];
                get_prim(d, i, j-1, xl, yl, &pl);
                get_prim(d, i, j,   xr, yr, &pr);
                real_t fu = (pl.u+pr.u)*0.5;
                real_t fv = (pl.v+pr.v)*0.5;
                for (int_t fn = 0; fn < F_COUNT; fn++) {
                    real_t fl = get_f(d, fn, i, j-1, xl, yl) * gw;
                    il.xx[fn] += lm*fv*fl;
                    il.yy[fn] += lp*fv*fl;
                    il.xy[fn] += mu*fu*fl;
                    real_t fr = get_f(d, fn, i, j,   xr, yr) * gw;
                    ir.xx[fn] += lm*fv*fr;
                    ir.yy[fn] += lp*fv*fr;
                    ir.xy[fn] += mu*fu*fr;
                }
            }
        }
    }
}


__global__
void calc_grad_surface_int(data_t d)
{
    CUDA_DEFINE_INDEXES(i, j, idx); 
    CUDA_LOOP(i, j, idx)
    {
        for (int_t fn = 0; fn < F_COUNT; fn++) {
            d.d.tau_int[idx].xx[fn] += (d.d.tau_xl[idx].xx[fn]-d.d.tau_xr[idx].xx[fn]);
            d.d.tau_int[idx].xx[fn] += (d.d.tau_yl[idx].xx[fn]-d.d.tau_yr[idx].xx[fn]);

            d.d.tau_int[idx].yy[fn] += (d.d.tau_xl[idx].yy[fn]-d.d.tau_xr[idx].yy[fn]);
            d.d.tau_int[idx].yy[fn] += (d.d.tau_yl[idx].yy[fn]-d.d.tau_yr[idx].yy[fn]);

            d.d.tau_int[idx].xy[fn] += (d.d.tau_xl[idx].xy[fn]-d.d.tau_xr[idx].xy[fn]);
            d.d.tau_int[idx].xy[fn] += (d.d.tau_yl[idx].xy[fn]-d.d.tau_yr[idx].xy[fn]);
        }
    }
}


__global__
void calc_grad_new_fields(data_t d)
{
    CUDA_DEFINE_INDEXES(i, j, idx); 
    CUDA_LOOP(i, j, idx) {
        tensor_t& tau   = d.d.tau[idx];
        tensor_t& tau_i = d.d.tau_int[idx];

        matr_vect_mult(d.d.cells[idx].a_inv, tau_i.xx, tau.xx);
        matr_vect_mult(d.d.cells[idx].a_inv, tau_i.yy, tau.yy);
        matr_vect_mult(d.d.cells[idx].a_inv, tau_i.xy, tau.xy);
    }
}

/**
 *  >>>>>>>>>>>>>>>>>>>>>>>>>>>>>   GRAD
 */



__global__
void calc_volume_int(data_t d)
{
    CUDA_DEFINE_INDEXES(i, j, idx); 
    CUDA_LOOP(i, j, idx) {
        prim_t prim;
        tau_t tau;
        real_t fr, fu, fv, fe, fc, df_dx;
        real_t gr, gu, gv, ge, gc, df_dy;
        // cell_t& c = d.d.cells[idx];
        for (int_t k = 0; k < 4; k++) {
            get_prim(d, i, j, d.d.cells[idx].gpv[k][0], d.d.cells[idx].gpv[k][1], &prim);

            fr = prim.r*prim.u;
            fu = fr*prim.u+prim.p;
            fv = fr*prim.v;
            fe = fr*(prim.E+prim.p/prim.r);
            fc = prim.r*prim.c*prim.u;

            gr = prim.r*prim.v;
            gu = gr*prim.u;
            gv = gr*prim.v+prim.p;
            ge = gr*(prim.E+prim.p/prim.r);
            gc = prim.r*prim.c*prim.v;

#ifdef VISC
            get_tau(d, i, j, d.d.cells[idx].gpv[k][0], d.d.cells[idx].gpv[k][1], &tau);
            fu -= tau.xx;
            fv -= tau.xy;
            fe -= (tau.xx*prim.u + tau.xy*prim.v);

            gu -= tau.xy;
            gv -= tau.yy;
            ge -= (tau.xy*prim.u + tau.yy*prim.v);
#endif

            for (int_t fn = 0; fn < F_COUNT; fn++) {
                df_dx = get_df_dx(d, fn, i, j, d.d.cells[idx].gpv[k][0], d.d.cells[idx].gpv[k][1]);
                df_dy = get_df_dy(d, fn, i, j, d.d.cells[idx].gpv[k][0], d.d.cells[idx].gpv[k][1]);

                d.d.fld_int[idx].ro[fn] -= d.d.cells[idx].gwv[k]*fr*df_dx+d.d.cells[idx].gwv[k]*gr*df_dy;
                d.d.fld_int[idx].ru[fn] -= d.d.cells[idx].gwv[k]*fu*df_dx+d.d.cells[idx].gwv[k]*gu*df_dy;
                d.d.fld_int[idx].rv[fn] -= d.d.cells[idx].gwv[k]*fv*df_dx+d.d.cells[idx].gwv[k]*gv*df_dy;
                d.d.fld_int[idx].re[fn] -= d.d.cells[idx].gwv[k]*fe*df_dx+d.d.cells[idx].gwv[k]*ge*df_dy;
                d.d.fld_int[idx].rc[fn] -= d.d.cells[idx].gwv[k]*fc*df_dx+d.d.cells[idx].gwv[k]*gc*df_dy;
            }
        }
    }
}

__device__
void calc_flux_x(prim_t pl, prim_t pr, cons_t* flx)
{
#ifdef FLUX_HLLC
    calc_flux_hllc(
        pl.r, pl.p, pl.u, pl.v, pl.c,
        pr.r, pr.p, pr.u, pr.v, pr.c,
        flx->ro, flx->ru, flx->rv, flx->re, flx->rc);
#else
    real_t frl = pl.r*pl.u;
    real_t ful = frl*pl.u+pl.p;
    real_t fvl = frl*pl.v;
    real_t fel = frl*(pl.E+pl.p/pl.r);
    real_t fcl = frl*pl.c;
    //real_t gaml = get_gam(pl.c);

    real_t frr = pr.r*pr.u;
    real_t fur = frr*pr.u+pr.p;
    real_t fvr = frr*pr.v;
    real_t fer = frr*(pr.E+pr.p/pr.r);
    real_t fcr = frr*pr.c;
    //real_t gamr = get_gam(pr.c);

    real_t alpha = MAX(fabs(pl.u)+sqrt(pl.gam*pl.p/pl.r), fabs(pr.u)+sqrt(pr.gam*pr.p/pr.r));

    flx->ro = 0.5*(frl+frr-alpha*(pr.r-pl.r));
    flx->ru = 0.5*(ful+fur-alpha*(pr.r*pr.u-pl.r*pl.u));
    flx->rv = 0.5*(fvl+fvr-alpha*(pr.r*pr.v-pl.r*pl.v));
    flx->re = 0.5*(fel+fer-alpha*(pr.r*pr.E-pl.r*pl.E));
    flx->rc = 0.5*(fcl+fcr-alpha*(pr.r*pr.c-pl.r*pl.c));
#endif
}

__device__
void calc_flux_y(prim_t pl, prim_t pr, cons_t* flx)
{
#ifdef FLUX_HLLC
    calc_flux_hllc(
        pl.r, pl.p, pl.v, pl.u, pl.c,
        pr.r, pr.p, pr.v, pr.u, pr.c,
        flx->ro, flx->rv, flx->ru, flx->re, flx->rc);
#else
    real_t frl = pl.r*pl.v;
    real_t ful = frl*pl.u;
    real_t fvl = frl*pl.v+pl.p;
    real_t fel = frl*(pl.E+pl.p/pl.r);
    real_t fcl = frl*pl.c;
    //real_t gaml = get_gam(pl.c);

    real_t frr = pr.r*pr.v;
    real_t fur = frr*pr.u;
    real_t fvr = frr*pr.v+pr.p;
    real_t fer = frr*(pr.E+pr.p/pr.r);
    real_t fcr = frr*pr.c;
    //real_t gamr = get_gam(pr.c);

    real_t alpha = MAX(fabs(pl.v)+sqrt(pl.gam*pl.p/pl.r), fabs(pr.v)+sqrt(pr.gam*pr.p/pr.r));

    flx->ro = 0.5*(frl+frr-alpha*(pr.r-pl.r));
    flx->ru = 0.5*(ful+fur-alpha*(pr.r*pr.u-pl.r*pl.u));
    flx->rv = 0.5*(fvl+fvr-alpha*(pr.r*pr.v-pl.r*pl.v));
    flx->re = 0.5*(fel+fer-alpha*(pr.r*pr.E-pl.r*pl.E));
    flx->rc = 0.5*(fcl+fcr-alpha*(pr.r*pr.c-pl.r*pl.c));
#endif
}


#define _FLD_COPY(IDST, JDST, ISRC, JSRC)\
            i_dst = get_idx(IDST, JDST);\
            i_src = get_idx(ISRC, JSRC);\
            fld[i_dst].ro[k] = fld[i_src].ro[k];\
            fld[i_dst].ru[k] = fld[i_src].ru[k];\
            fld[i_dst].rv[k] = fld[i_src].rv[k];\
            fld[i_dst].re[k] = fld[i_src].re[k];\
            fld[i_dst].rc[k] = fld[i_src].rc[k];

__global__
void fill_boundary(fields_t *fld) {
    CUDA_DEFINE_INDEXES(i, j, idx); 
    int_t i_dst, i_src;
    if (i == 0 && 1 <= j && j <= NY) {
        for (int_t k = 0; k < F_COUNT; k++) {
            _FLD_COPY(0, j, NX, j);
            _FLD_COPY(NX+1, j, 1, j);
        }
    }
    if (1 <= i && i <= NX && j == 0) {
        for (int_t k = 0; k < F_COUNT; k++) {
            _FLD_COPY(i, 0, i, NY);
            _FLD_COPY(i, NY+1, i, 1);
        }
    }
}
#undef _FLD_COPY


__global__
void calc_surface_flx(data_t d)
{
    CUDA_DEFINE_INDEXES(i, j, idx); 
    // X direction
    {
        if (1 <= i && i <= NX+1 && 1 <= j && j <= NY) {
            fields_t &il = d.d.flx_xl[get_idx(i-1, j)];
            fields_t &ir = d.d.flx_xr[idx];
            ZERO_FLD(ir); //memset(&ir, 0, sizeof(fields_t)); //todo
            ZERO_FLD(il); //memset(&il, 0, sizeof(fields_t));
            for (int_t k = 0; k < 2; k++) {
                prim_t pl, pr;
                cons_t flx;
                tau_t taul, taur;
                real_t xl = d.d.cells[get_idx(i-1, j)].gpl[k][0]+HX;
                real_t yl = d.d.cells[get_idx(i-1, j)].gpl[k][1];
                real_t xr = d.d.cells[idx].gpl[k][0];
                real_t yr = d.d.cells[idx].gpl[k][1];
                get_prim(d, i-1, j, xl, yl, &pl);
                get_prim(d, i,   j, xr, yr, &pr);
                get_tau(d, i, j-1, xr, yr, &taul);
                get_tau(d, i, j,   xr, yr, &taur);
                calc_flux_x(pl, pr, &flx);
#ifdef VISC
                flx.ru -= 0.5*(taul.xx+taur.xx);
                flx.rv -= 0.5*(taul.xy+taur.xy);
                flx.re -= 0.5*(taul.xx*pl.u + taul.xy*pl.v + taur.xx*pr.u + taur.xy*pr.v);
#endif
                for (int_t fn = 0; fn < F_COUNT; fn++) {
                    real_t fl = get_f(d, fn, i-1, j, xl, yl);
                    il.ro[fn] += d.d.cells[idx].gwl[k]*flx.ro*fl;
                    il.ru[fn] += d.d.cells[idx].gwl[k]*flx.ru*fl;
                    il.rv[fn] += d.d.cells[idx].gwl[k]*flx.rv*fl;
                    il.re[fn] += d.d.cells[idx].gwl[k]*flx.re*fl;
                    il.rc[fn] += d.d.cells[idx].gwl[k]*flx.rc*fl;
                    real_t fr = get_f(d, fn, i,   j, xr, yr);
                    ir.ro[fn] += d.d.cells[idx].gwl[k]*flx.ro*fr;
                    ir.ru[fn] += d.d.cells[idx].gwl[k]*flx.ru*fr;
                    ir.rv[fn] += d.d.cells[idx].gwl[k]*flx.rv*fr;
                    ir.re[fn] += d.d.cells[idx].gwl[k]*flx.re*fr;
                    ir.rc[fn] += d.d.cells[idx].gwl[k]*flx.rc*fr;
                }
            }
        }

    }
    __syncthreads();
    // Y direction
    {
        if (1 <= i && i <= NX && 1 <= j && j <= NY+1) {
            fields_t &il = d.d.flx_yl[get_idx(i, j-1)];
            fields_t &ir = d.d.flx_yr[idx];
            ZERO_FLD(ir); //memset(&ir, 0, sizeof(fields_t));
            ZERO_FLD(il); //memset(&il, 0, sizeof(fields_t));
            for (int_t k = 0; k < 2; k++) {
                prim_t pl, pr;
                cons_t flx;
                tau_t taul, taur;
                real_t xl  = d.d.cells[get_idx(i, j-1)].gpb[k][0];
                real_t yl  = d.d.cells[get_idx(i, j-1)].gpb[k][1]+HY;
                real_t xr  = d.d.cells[idx].gpb[k][0];
                real_t yr  = d.d.cells[idx].gpb[k][1];
                real_t gw = d.d.cells[idx].gwb[k];
                get_prim(d, i, j-1, xl, yl, &pl);
                get_prim(d, i, j,   xr, yr, &pr);
                calc_flux_y(pl, pr, &flx);
#ifdef VISC
                get_tau(d, i, j-1, xr, yr, &taul);
                get_tau(d, i, j,   xr, yr, &taur);
                flx.ru -= 0.5*(taul.xy+taur.xy);
                flx.rv -= 0.5*(taul.yy+taur.yy);
                flx.re -= 0.5*(taul.xy*pl.u + taul.yy*pl.v + taur.xy*pr.u + taur.yy*pr.v);
#endif
                for (int_t fn = 0; fn < F_COUNT; fn++) {
                    real_t fl = get_f(d, fn, i, j-1, xl, yl);
                    il.ro[fn] += gw*flx.ro*fl;
                    il.ru[fn] += gw*flx.ru*fl;
                    il.rv[fn] += gw*flx.rv*fl;
                    il.re[fn] += gw*flx.re*fl;
                    il.rc[fn] += gw*flx.rc*fl;
                    real_t fr = get_f(d, fn, i, j, xr, yr);
                    ir.ro[fn] += gw*flx.ro*fr;
                    ir.ru[fn] += gw*flx.ru*fr;
                    ir.rv[fn] += gw*flx.rv*fr;
                    ir.re[fn] += gw*flx.re*fr;
                    ir.rc[fn] += gw*flx.rc*fr;
                }
            }
        }
    }
}



__global__
void calc_surface_int(data_t d)
{
    CUDA_DEFINE_INDEXES(i, j, idx); 
    CUDA_LOOP(i, j, idx)
    {
        for (int_t fn = 0; fn < F_COUNT; fn++) {
            d.d.fld_int[idx].ro[fn] += (d.d.flx_xl[idx].ro[fn]-d.d.flx_xr[idx].ro[fn]);
            d.d.fld_int[idx].ro[fn] += (d.d.flx_yl[idx].ro[fn]-d.d.flx_yr[idx].ro[fn]);

            d.d.fld_int[idx].ru[fn] += (d.d.flx_xl[idx].ru[fn]-d.d.flx_xr[idx].ru[fn]);
            d.d.fld_int[idx].ru[fn] += (d.d.flx_yl[idx].ru[fn]-d.d.flx_yr[idx].ru[fn]);

            d.d.fld_int[idx].rv[fn] += (d.d.flx_xl[idx].rv[fn]-d.d.flx_xr[idx].rv[fn]);
            d.d.fld_int[idx].rv[fn] += (d.d.flx_yl[idx].rv[fn]-d.d.flx_yr[idx].rv[fn]);

            d.d.fld_int[idx].re[fn] += (d.d.flx_xl[idx].re[fn]-d.d.flx_xr[idx].re[fn]);
            d.d.fld_int[idx].re[fn] += (d.d.flx_yl[idx].re[fn]-d.d.flx_yr[idx].re[fn]);

            d.d.fld_int[idx].rc[fn] += (d.d.flx_xl[idx].rc[fn]-d.d.flx_xr[idx].rc[fn]);
            d.d.fld_int[idx].rc[fn] += (d.d.flx_yl[idx].rc[fn]-d.d.flx_yr[idx].rc[fn]);
        }
    }
}



__global__
void calc_new_fields(data_t d)
{
    CUDA_DEFINE_INDEXES(i, j, idx); 
    CUDA_LOOP(i, j, idx) {
        fields_t tmp;
        fields_t& fld_i = d.d.fld_int[idx];

        matr_vect_mult(d.d.cells[idx].a_inv, fld_i.ro, tmp.ro);
        matr_vect_mult(d.d.cells[idx].a_inv, fld_i.ru, tmp.ru);
        matr_vect_mult(d.d.cells[idx].a_inv, fld_i.rv, tmp.rv);
        matr_vect_mult(d.d.cells[idx].a_inv, fld_i.re, tmp.re);
        matr_vect_mult(d.d.cells[idx].a_inv, fld_i.rc, tmp.rc);

        for (int_t k = 0; k < F_COUNT; k++) {
            d.d.fld[idx].ro[k] -= NORM_DBL(d.g.tau*tmp.ro[k]);
            d.d.fld[idx].ru[k] -= NORM_DBL(d.g.tau*tmp.ru[k]);
            d.d.fld[idx].rv[k] -= NORM_DBL(d.g.tau*tmp.rv[k]);
            d.d.fld[idx].re[k] -= NORM_DBL(d.g.tau*tmp.re[k]);
            d.d.fld[idx].rc[k] -= NORM_DBL(d.g.tau*tmp.rc[k]);
        }
    }
}



__global__
void calc_dg_op_result_with_inv_a(data_t d)
{
    CUDA_DEFINE_INDEXES(i, j, idx); 
    CUDA_LOOP(i, j, idx) {
        fields_t tmp;
        fields_t& fld_i = d.d.fld_int[idx];
        fields_t& fld_r = d.d.fld_dg_res[idx];

        matr_vect_mult(d.d.cells[idx].a_inv, fld_i.ro, tmp.ro);
        matr_vect_mult(d.d.cells[idx].a_inv, fld_i.ru, tmp.ru);
        matr_vect_mult(d.d.cells[idx].a_inv, fld_i.rv, tmp.rv);
        matr_vect_mult(d.d.cells[idx].a_inv, fld_i.re, tmp.re);
        matr_vect_mult(d.d.cells[idx].a_inv, fld_i.rc, tmp.rc);

        for (int_t k = 0; k < F_COUNT; k++) {
            fld_r.ro[k] = (d.d.fld[idx].ro[k]-d.d.fld[idx].ro[k])/d.g.tau - tmp.ro[k];
            fld_r.ru[k] = (d.d.fld[idx].ru[k]-d.d.fld[idx].ru[k])/d.g.tau - tmp.ru[k];
            fld_r.rv[k] = (d.d.fld[idx].rv[k]-d.d.fld[idx].rv[k])/d.g.tau - tmp.rv[k];
            fld_r.re[k] = (d.d.fld[idx].re[k]-d.d.fld[idx].re[k])/d.g.tau - tmp.re[k];
            fld_r.rc[k] = (d.d.fld[idx].rc[k]-d.d.fld[idx].rc[k])/d.g.tau - tmp.rc[k];
        }
    }
}



__global__
void calc_dg_op_result(data_t d)
{
    CUDA_DEFINE_INDEXES(i, j, idx); 
    CUDA_LOOP(i, j, idx) {
        fields_t tmp;
        fields_t& fld_i = d.d.fld_int[idx];
        fields_t& fld_r = d.d.fld_dg_res[idx];

        for (int_t k = 0; k < F_COUNT; k++) {
            tmp.ro[k] = (d.d.fld[idx].ro[k]-d.d.fld_old[idx].ro[k])/d.g.tau;
            tmp.ru[k] = (d.d.fld[idx].ru[k]-d.d.fld_old[idx].ru[k])/d.g.tau;
            tmp.rv[k] = (d.d.fld[idx].rv[k]-d.d.fld_old[idx].rv[k])/d.g.tau;
            tmp.re[k] = (d.d.fld[idx].re[k]-d.d.fld_old[idx].re[k])/d.g.tau;
            tmp.rc[k] = (d.d.fld[idx].rc[k]-d.d.fld_old[idx].rc[k])/d.g.tau;
        }
        matr_vect_mult(d.d.cells[idx].a, tmp.ro, fld_r.ro);
        matr_vect_mult(d.d.cells[idx].a, tmp.ru, fld_r.ru);
        matr_vect_mult(d.d.cells[idx].a, tmp.rv, fld_r.rv);
        matr_vect_mult(d.d.cells[idx].a, tmp.re, fld_r.re);
        matr_vect_mult(d.d.cells[idx].a, tmp.rc, fld_r.rc);

        for (int_t k = 0; k < F_COUNT; k++) {
            fld_r.ro[k] -= fld_i.ro[k];
            fld_r.ru[k] -= fld_i.ru[k];
            fld_r.rv[k] -= fld_i.rv[k];
            fld_r.re[k] -= fld_i.re[k];
            fld_r.rc[k] -= fld_i.rc[k];
        }
    }
}



__global__
void calc_limiter(data_t d)
{
    CUDA_DEFINE_INDEXES(i, j, idx); 
    CUDA_LOOP(i, j, idx) {
        d.d.lim_psi[idx].ro = 1.;
        d.d.lim_psi[idx].ru = 1.;
        d.d.lim_psi[idx].rv = 1.;
        d.d.lim_psi[idx].re = 1.;
        d.d.lim_psi[idx].rc = 1.;
    }
    __syncthreads();
    CUDA_LOOP(i, j, idx) {
        cons_t max, min, um, u, psi[16];
        cell_t& c = d.d.cells[idx];
        int_t neigh[8][2] = {
                {i-1, j},
                {i+1, j},
                {i, j-1},
                {i, j+1},
                {i-1, j-1},
                {i+1, j-1},
                {i-1, j+1},
                {i+1, j+1},
        };
        real_t corners[16][2] = {
                {c.lo[0], c.lo[1]},
                {c.hi[0], c.lo[1]},
                {c.lo[0], c.hi[1]},
                {c.hi[0], c.hi[1]},
                {c.gpv[0][0], c.gpv[0][1]},
                {c.gpv[1][0], c.gpv[1][1]},
                {c.gpv[2][0], c.gpv[2][1]},
                {c.gpv[3][0], c.gpv[3][1]},
                {c.gpl[0][0], c.gpl[0][1]},
                {c.gpl[1][0], c.gpl[1][1]},
                {c.gpl[0][0]+HX, c.gpl[0][1]},
                {c.gpl[1][0]+HX, c.gpl[1][1]},
                {c.gpb[0][0], c.gpb[0][1]},
                {c.gpb[1][0], c.gpb[1][1]},
                {c.gpb[0][0], c.gpb[0][1]+HY},
                {c.gpb[1][0], c.gpb[1][1]+HY},
        };
        get_cons(d, i, j, c.c[0], c.c[1], &um);
        min = um;
        max = um;
        for (int_t k = 0; k < 8; k++) {
            int_t ii = neigh[k][0];
            int_t jj = neigh[k][1];
            if (ii < 0 || ii >= NX || jj < 0 || jj >= NY) {
                continue;
            }
            get_cons(d, ii, jj, d.d.cells[get_idx(ii, jj)].c[0], d.d.cells[get_idx(ii, jj)].c[1], &u);
            if (max.ro < u.ro) max.ro = u.ro;
            if (max.ru < u.ru) max.ru = u.ru;
            if (max.rv < u.rv) max.rv = u.rv;
            if (max.re < u.re) max.re = u.re;
            if (max.rc < u.rc) max.rc = u.rc;

            if (min.ro > u.ro) min.ro = u.ro;
            if (min.ru > u.ru) min.ru = u.ru;
            if (min.rv > u.rv) min.rv = u.rv;
            if (min.re > u.re) min.re = u.re;
            if (min.rc > u.rc) min.rc = u.rc;
        }
        for (int_t k = 0; k < 16; k++) {
            get_cons(d, i, j, corners[k][0], corners[k][1], &u);
            real_t du;
            // RO
            du = u.ro-um.ro;
            if (du > 0.) {
                psi[k].ro = MIN(1., (max.ro-um.ro)/du);
            }
            else if (du < 0.) {
                psi[k].ro = MIN(1., (min.ro-um.ro)/du);
            }
            else {
                psi[k].ro = 1.;
            }
            // RU
            du = u.ru-um.ru;
            if (du > 0.) {
                psi[k].ru = MIN(1., (max.ru-um.ru)/du);
            }
            else if (du < 0.) {
                psi[k].ru = MIN(1., (min.ru-um.ru)/du);
            }
            else {
                psi[k].ru = 1.;
            }
            // RV
            du = u.rv-um.rv;
            if (du > 0.) {
                psi[k].rv = MIN(1., (max.rv-um.rv)/du);
            }
            else if (du < 0.) {
                psi[k].rv = MIN(1., (min.rv-um.rv)/du);
            }
            else {
                psi[k].rv = 1.;
            }
            // RE
            du = u.re-um.re;
            if (du > 0.) {
                psi[k].re = MIN(1., (max.re-um.re)/du);
            }
            else if (du < 0.) {
                psi[k].re = MIN(1., (min.re-um.re)/du);
            }
            else {
                psi[k].re = 1.;
            }
            // RC
            du = u.rc-um.rc;
            if (du > 0.) {
                psi[k].rc = MIN(1., (max.rc-um.rc)/du);
            }
            else if (du < 0.) {
                psi[k].rc = MIN(1., (min.rc-um.rc)/du);
            }
            else {
                psi[k].rc = 1.;
            }
        }
        d.d.lim_psi[idx].ro = psi[0].ro;
        d.d.lim_psi[idx].ru = psi[0].ru;
        d.d.lim_psi[idx].rv = psi[0].rv;
        d.d.lim_psi[idx].re = psi[0].re;
        d.d.lim_psi[idx].rc = psi[0].rc;
        for (int_t k = 1; k < 16; k++) {
            if (d.d.lim_psi[idx].ro > psi[k].ro) d.d.lim_psi[idx].ro = psi[k].ro;
            if (d.d.lim_psi[idx].ru > psi[k].ru) d.d.lim_psi[idx].ru = psi[k].ru;
            if (d.d.lim_psi[idx].rv > psi[k].rv) d.d.lim_psi[idx].rv = psi[k].rv;
            if (d.d.lim_psi[idx].re > psi[k].re) d.d.lim_psi[idx].re = psi[k].re;
            if (d.d.lim_psi[idx].rc > psi[k].rc) d.d.lim_psi[idx].rc = psi[k].rc;
        }
    }
    __syncthreads();
    CUDA_LOOP(i, j, idx) {
        for (int_t k = 1; k < F_COUNT; k++) {
            d.d.fld[idx].ro[k] = NORM_DBL(d.d.fld[idx].ro[k]*d.d.lim_psi[idx].ro);
            d.d.fld[idx].ru[k] = NORM_DBL(d.d.fld[idx].ru[k]*d.d.lim_psi[idx].ru);
            d.d.fld[idx].rv[k] = NORM_DBL(d.d.fld[idx].rv[k]*d.d.lim_psi[idx].rv);
            d.d.fld[idx].re[k] = NORM_DBL(d.d.fld[idx].re[k]*d.d.lim_psi[idx].re);
            d.d.fld[idx].rc[k] = NORM_DBL(d.d.fld[idx].rc[k]*d.d.lim_psi[idx].rc);
        }
    }
}



void calc_new_timestep(data_t *d)
{
    d->g.tau = TAU;

    // real_t umax = 0.;
    // for (int_t i = 0; i < NX; i++) {
    //     for (int_t j = 0; j < NY; j++) {
    //         prim_t prim;
    //         cell_t& c = cells[idx];
    //         real_t corners[17][2] = {
    //                 {c.c[0], c.c[1]},
    //                 {c.lo[0], c.lo[1]},
    //                 {c.hi[0], c.lo[1]},
    //                 {c.lo[0], c.hi[1]},
    //                 {c.hi[0], c.hi[1]},
    //                 {c.gpv[0][0], c.gpv[0][1]},
    //                 {c.gpv[1][0], c.gpv[1][1]},
    //                 {c.gpv[2][0], c.gpv[2][1]},
    //                 {c.gpv[3][0], c.gpv[3][1]},
    //                 {c.gpl[0][0], c.gpl[0][1]},
    //                 {c.gpl[1][0], c.gpl[1][1]},
    //                 {c.gpl[0][0]+HX, c.gpl[0][1]},
    //                 {c.gpl[1][0]+HX, c.gpl[1][1]},
    //                 {c.gpb[0][0], c.gpb[0][1]},
    //                 {c.gpb[1][0], c.gpb[1][1]},
    //                 {c.gpb[0][0], c.gpb[0][1]+HY},
    //                 {c.gpb[1][0], c.gpb[1][1]+HY},
    //         };
    //         for (int_t k = 0; k < 17; k++) {
    //             get_prim(i, j, corners[k][0], corners[k][1], prim);
    //             umax = MAX(umax, MAX(fabs(prim.u), fabs(prim.v))+sqrt(GAM*prim.p/prim.r));
    //         }
    //     }
    // }
    // tau = MIN(TAU, CFL*MIN(HX, HY)/umax);
}



__global__
void calc_rk2_last_step(data_t d)
{
    CUDA_DEFINE_INDEXES(i, j, idx); 
    CUDA_LOOP(i, j, idx) {
        for (int_t k = 0; k < F_COUNT; k++) {
            d.d.fld[idx].ro[k] += d.d.fld_old[idx].ro[k];
            d.d.fld[idx].ru[k] += d.d.fld_old[idx].ru[k];
            d.d.fld[idx].rv[k] += d.d.fld_old[idx].rv[k];
            d.d.fld[idx].re[k] += d.d.fld_old[idx].re[k];
            d.d.fld[idx].rc[k] += d.d.fld_old[idx].rc[k];

            d.d.fld[idx].ro[k] *= 0.5;
            d.d.fld[idx].ru[k] *= 0.5;
            d.d.fld[idx].rv[k] *= 0.5;
            d.d.fld[idx].re[k] *= 0.5;
            d.d.fld[idx].rc[k] *= 0.5;
        }
    }
}



__host__
inline void rk_step(data_t *d) {
    krnl_zero_int<<<grid, threads>>>(*d);
    fill_boundary<<<grid, threads>>>(d->d.fld);
#ifdef VISC
    krnl_krnl_zero_int<<<grid, threads>>>(*d);
    calc_grad_volume_int<<<grid, threads>>>(*d);
    calc_grad_surface_flx<<<grid, threads>>>(*d);
    calc_grad_surface_int<<<grid, threads>>>(*d);
    calc_grad_new_fields<<<grid, threads>>>(*d);
    fill_grad_boundary<<<grid, threads>>>(d->d.tau);
#endif
    calc_volume_int<<<grid, threads>>>(*d);
    calc_surface_flx<<<grid, threads>>>(*d);
    calc_surface_int<<<grid, threads>>>(*d);
    calc_new_fields<<<grid, threads>>>(*d);
}


/**
 * 
 */
__host__
inline void dg_operator(data_t *d, fields_t *fld_in, fields_t *fld_out) {
    copy_device_to_device(d->d.fld_dg_stash, d->d.fld);
    copy_device_to_device(d->d.fld, fld_in);
    
    krnl_zero_int<<<grid, threads>>>(*d);
    fill_boundary<<<grid, threads>>>(d->d.fld);
#ifdef VISC
    krnl_krnl_zero_int<<<grid, threads>>>(*d);
    calc_grad_volume_int<<<grid, threads>>>(*d);
    calc_grad_surface_flx<<<grid, threads>>>(*d);
    calc_grad_surface_int<<<grid, threads>>>(*d);
    calc_grad_new_fields<<<grid, threads>>>(*d);
    fill_grad_boundary<<<grid, threads>>>(d->d.tau);
#endif
    calc_volume_int<<<grid, threads>>>(*d);
    calc_surface_flx<<<grid, threads>>>(*d);
    calc_surface_int<<<grid, threads>>>(*d);
    calc_dg_op_result<<<grid, threads>>>(*d);
    copy_device_to_device(d->d.fld, d->d.fld_dg_stash);
    copy_device_to_device(fld_out, d->d.fld_dg_res);
}



/**
 * y := a*x+y
 */
__global__
void calc_axpy(data_t *d, fields_t *x, fields_t *y, real_t a = 1.0){
    CUDA_DEFINE_INDEXES(i, j, idx); 
    CUDA_LOOP(i, j, idx) {
        for (int_t k = 0; k < F_COUNT; k++) {
            y[idx].ro[k] += x[idx].ro[k]*a;
            y[idx].ru[k] += x[idx].ru[k]*a;
            y[idx].rv[k] += x[idx].rv[k]*a;
            y[idx].re[k] += x[idx].re[k]*a;
            y[idx].rc[k] += x[idx].rc[k]*a;
        }
    }
}



/**
 * fld *= a
 */
__global__
void calc_mult_scalar(data_t *d, fields_t *fld, real_t a) {
    CUDA_DEFINE_INDEXES(i, j, idx); 
    CUDA_LOOP(i, j, idx) {
        for (int_t k = 0; k < F_COUNT; k++) {
            fld[idx].ro[k] *= a;
            fld[idx].ru[k] *= a;
            fld[idx].rv[k] *= a;
            fld[idx].re[k] *= a;
            fld[idx].rc[k] *= a;
        }
    }
}



__host__ 
inline void calc_jac_fld(data_t *d, fields_t *fld_in, fields_t *fld_out) {
    real_t epsilon = EPS_J; // TODO epsilon
    copy_device_to_device(d->d.fld_tmp1, d->d.fld);
    dg_operator(d, d->d.fld_tmp1, d->d.fld_tmp2);
    calc_axpy<<<grid, threads>>>(d, fld_in, d->d.fld_tmp1, epsilon); 
    dg_operator(d, d->d.fld_tmp1, fld_out);
    calc_axpy<<<grid, threads>>>(d, d->d.fld_tmp2, fld_out, -1.0); 
    calc_mult_scalar<<<grid, threads>>>(d, fld_out, 1./epsilon); 
}

__global__ 
void calc_scal_prod(data_t *d, fields_t *fld_u, fields_t *fld_v, real_t *result) {
	__shared__ real_t cache[threads];
	int tid = threadIdx.x + blockIdx.x * blockDim.x;
	int cacheIndex = threadIdx.x;
	
	float temp = 0;
	while (tid < N_SIZE) {
        for (int_t k = 0; k < F_COUNT; k++) {
            temp += fld_u[tid].ro[k] * fld_v[tid].ro[k];
            temp += fld_u[tid].ru[k] * fld_v[tid].ru[k];
            temp += fld_u[tid].rv[k] * fld_v[tid].rv[k];
            temp += fld_u[tid].re[k] * fld_v[tid].re[k];
            temp += fld_u[tid].rc[k] * fld_v[tid].rc[k];
        }
		tid += blockDim.x * gridDim.x;
	}
	
	// set the cache values
	cache[cacheIndex] = temp;
	
	// synchronize threads in this block
	__syncthreads();
	
	// for reductions, threadsPerBlock must be a power of 2
	// because of the following code
	int i = blockDim.x/2;
	while (i != 0){
		if (cacheIndex < i)
			cache[cacheIndex] += cache[cacheIndex + i];
		__syncthreads();
		i /= 2;
	}
	
	if (cacheIndex == 0)
		result[blockIdx.x] = cache[0];
 }



void step(data_t *d)
{
    copy_to_old(*d);
    {   // RK step 1/2
        rk_step(d);
        calc_limiter<<<grid, threads>>>(*d);
    }
    {   // RK step 2/2
        rk_step(d);
        calc_rk2_last_step<<<grid, threads>>>(*d);
        calc_limiter<<<grid, threads>>>(*d);
    }

    if (d->g.istep % FILE_OUT == 0)
    {
        save(d);

    }
    if (d->g.istep % LOG_OUT == 0) {
        printf ("step = %d\t\t t = %e\t\t dt = %e\n", d->g.istep, d->g.t, d->g.tau);
    }
    calc_new_timestep(d);
}



int_t main(int_t argc, char* argv[])
{
	init(&data);
	save(&data);
    calc_new_timestep(&data);
    printf("after dt = %e\n", data.g.tau);
	while (data.g.t < TMAX)
	{
		data.g.t += data.g.tau;
        data.g.istep++;
        step(&data);
	}
	done();
	return 0;
}



__global__
void calc_prim(data_t d)
{
    CUDA_DEFINE_INDEXES(i, j, idx); 
    CUDA_LOOP(i, j, idx) {
        get_prim(d, i, j, d.d.cells[idx].c[0], d.d.cells[idx].c[1], &(d.d.prim[idx]));
        // prim_r[idx] =  prim.r;
        // prim_u[idx] =  prim.u;
        // prim_v[idx] =  prim.v;
        // prim_e[idx] =  prim.e;
        // prim_E[idx] =  prim.E;
        // prim_p[idx] =  prim.p;
	}
}



__host__
void get_all_prim(data_t d)
{
    calc_prim<<<grid, threads>>>(d);
    d.copy_prim_to_host();
    for (int_t i = 0; i < NX; i++) {
        for (int_t j = 0; j < NY; j++) {
		    prim_r[i][j] =  d.h.prim[get_idx(i+1, j+1)].r;
			prim_u[i][j] =  d.h.prim[get_idx(i+1, j+1)].u;
			prim_v[i][j] =  d.h.prim[get_idx(i+1, j+1)].v;
			prim_e[i][j] =  d.h.prim[get_idx(i+1, j+1)].e;
			prim_E[i][j] =  d.h.prim[get_idx(i+1, j+1)].E;
			prim_p[i][j] =  d.h.prim[get_idx(i+1, j+1)].p;
			prim_c[i][j] =  d.h.prim[get_idx(i+1, j+1)].c;
		}
	}
}



__host__
void get_all_fld(data_t d)
{
    d.copy_fld_to_host();
    for (int_t i = 0; i < NX; i++) {
        for (int_t j = 0; j < NY; j++) {
            for (int_t k = 0; k < F_COUNT; k++) {
                fld_ro[i][j][k] =  d.h.fld[get_idx(i+1, j+1)].ro[k];
                fld_ru[i][j][k] =  d.h.fld[get_idx(i+1, j+1)].ru[k];
                fld_rv[i][j][k] =  d.h.fld[get_idx(i+1, j+1)].rv[k];
                fld_re[i][j][k] =  d.h.fld[get_idx(i+1, j+1)].re[k];
                fld_rc[i][j][k] =  d.h.fld[get_idx(i+1, j+1)].rc[k];
            }
		}
	}
}



/*******************
void save_vtk(data_t d)
{
	char fName[50];

	snprintf(fName, 50, "res.%06d.vtk", d.g.nfile);
    FILE *fp = fopen(fName, "w");
	fprintf(fp, "# vtk DataFile Version 2.0\n");
	fprintf(fp, "results\n");
	fprintf(fp, "ASCII\n");
	fprintf(fp, "DATASET UNSTRUCTURED_GRID\n");


    int_t nx = NX;
    int_t ny = NY;

	int_t pCount = (nx+1)*(ny+1);
	fprintf(fp, "POINTS %d float\n", pCount);

	for (int_t j = 0; j <= ny; j++)
	{
		for (int_t i = 0; i <= nx; i++)
		{
			fprintf(fp, "%f %f %f  \n", XMIN+HX*i, YMIN+HY*j, 0.0);
		}
	}
	fprintf(fp, "\n");

	int_t cellsCount = nx*ny;

	fprintf(fp, "CELLS %d %d\n", cellsCount, 5*cellsCount);
	for (int_t i = 0; i < nx; i++)
	{
		for (int_t j = 0; j < ny; j++)
		{
			fprintf(fp, "4 %d %d %d %d  \n", j*(nx+1)+i, j*(nx+1)+i+1, (j+1)*(nx+1)+i+1, (j+1)*(nx+1)+i);
		}
	}
	fprintf(fp, "\n");

	fprintf(fp, "CELL_TYPES %d\n", cellsCount);
	for (int_t i = 0; i < cellsCount; i++) fprintf(fp, "9\n");
	fprintf(fp, "\n");

	fprintf(fp, "CELL_DATA %d\n", cellsCount);

	fprintf(fp, "SCALARS Density float 1\nLOOKUP_TABLE default\n");
    for (int_t i = 0; i < nx; i++)
    {
        for (int_t j = 0; j < ny; j++)
		{
		    fprintf(fp, "%f ", prim_r[i][j]);
		}
		fprintf(fp, "\n");
	}

	fprintf(fp, "SCALARS Conc float 1\nLOOKUP_TABLE default\n");
    for (int_t i = 0; i < nx; i++)
    {
        for (int_t j = 0; j < ny; j++)
		{
		    fprintf(fp, "%f ", prim_c[i][j]);
		}
		fprintf(fp, "\n");
	}

	fprintf(fp, "SCALARS Pressure float 1\nLOOKUP_TABLE default\n");
    for (int_t i = 0; i < nx; i++)
    {
        for (int_t j = 0; j < ny; j++)
		{
            fprintf(fp, "%f ", prim_p[i][j]);
		}
		fprintf(fp, "\n");
	}

    fprintf(fp, "SCALARS Energy(total) float 1\nLOOKUP_TABLE default\n");
    for (int_t i = 0; i < nx; i++)
    {
        for (int_t j = 0; j < ny; j++)
        {
            fprintf(fp, "%f ", prim_E[i][j]);
        }
        fprintf(fp, "\n");
    }

    fprintf(fp, "SCALARS Energy(inner) float 1\nLOOKUP_TABLE default\n");
    for (int_t i = 0; i < nx; i++)
    {
        for (int_t j = 0; j < ny; j++)
        {
            fprintf(fp, "%f ", prim_e[i][j]);
        }
        fprintf(fp, "\n");
    }

	fprintf(fp, "SCALARS Mach_number float 1\nLOOKUP_TABLE default\n");
    for (int_t i = 0; i < nx; i++)
    {
        for (int_t j = 0; j < ny; j++)
		{
			fprintf(fp, "%f ", sqrt((prim_u[i][j]*prim_u[i][j]+prim_v[i][j]*prim_v[i][j])/(get_gam(prim_c[i][j])*prim_p[i][j]/prim_r[i][j]))  );
		}
		fprintf(fp, "\n");
	}

	fprintf(fp, "VECTORS Velosity float\n");
    for (int_t i = 0; i < nx; i++)
    {
        for (int_t j = 0; j < ny; j++)
		{
            fprintf(fp, "%f %f %f  ", prim_u[i][j], prim_v[i][j], 0.0);
		}
		fprintf(fp, "\n");
	}

	fclose(fp);
	printf("File '%s' saved...\n", fName);
}
************************/



void save_npz(data_t d) {
    char fName[50];
    snprintf(fName, 50, "res.%06d.npz", d.g.nfile);

    cnpy::npz_save(fName, "R", &(prim_r[0][0]), {NX, NY}, "w");
    cnpy::npz_save(fName, "U", &(prim_u[0][0]), {NX, NY}, "a");
    cnpy::npz_save(fName, "V", &(prim_v[0][0]), {NX, NY}, "a");
    cnpy::npz_save(fName, "P", &(prim_p[0][0]), {NX, NY}, "a");
    cnpy::npz_save(fName, "E", &(prim_e[0][0]), {NX, NY}, "a");
    cnpy::npz_save(fName, "E_tot", &(prim_E[0][0]), {NX, NY}, "a");
    cnpy::npz_save(fName, "C", &(prim_c[0][0]), {NX, NY}, "a");

    cnpy::npz_save(fName, "RO", &(fld_ro[0][0][0]), {NX, NY, F_COUNT}, "a");
    cnpy::npz_save(fName, "RU", &(fld_ru[0][0][0]), {NX, NY, F_COUNT}, "a");
    cnpy::npz_save(fName, "RV", &(fld_rv[0][0][0]), {NX, NY, F_COUNT}, "a");
    cnpy::npz_save(fName, "RE", &(fld_re[0][0][0]), {NX, NY, F_COUNT}, "a");
    cnpy::npz_save(fName, "RC", &(fld_rc[0][0][0]), {NX, NY, F_COUNT}, "a");

    printf("File '%s' saved...\n", fName);
}



void save(data_t *d)
{
    FILE *fp;
    if (d->g.nfile == 0) {
        fp = fopen("out_files.txt", "w");
        fprintf(fp, "N,TIME,DT\n");
    }
    else {
        fp = fopen("out_files.txt", "a");
    }
    fprintf(fp, "%d,%d,%e,%e\n", d->g.nfile, d->g.istep, d->g.t, d->g.tau);
    fclose(fp);

    get_all_prim(*d);
    get_all_fld(*d);
    save_npz(*d);
    // save_vtk(*d);

    d->g.nfile++;
}
