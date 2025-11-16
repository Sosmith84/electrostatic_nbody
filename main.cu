#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#define CUDA_CHECK(err) \
    do { \
        cudaError_t err_ = (err); \
        if (err_ != cudaSuccess) { \
            fprintf(stderr, "CUDA error %s at %s:%d\n", \
                    cudaGetErrorString(err_), __FILE__, __LINE__); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// -------------------- Simulation parameters --------------------

struct SimParams {
    int   N;          // number of particles
    float k_e;        // Coulomb constant
    float dt;         // time step
    float softening;  // softening term to avoid singularities
    float domain;     // half-size of the square domain [-domain, domain]
};

__constant__ SimParams d_params;  // copy of params in constant memory

// -------------------- Device kernels --------------------

// Compute electrostatic forces on each particle (2D).
// SoA: x[i], y[i], q[i] -> produces fx[i], fy[i]
__global__
void computeForcesKernel(const float *x, const float *y,
                         const float *q,
                         float *fx, float *fy,
                         int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float xi = x[i];
    float yi = y[i];
    float qi = q[i];

    float fx_i = 0.0f;
    float fy_i = 0.0f;

    for (int j = 0; j < N; ++j) {
        if (j == i) continue;

        float dx = x[j] - xi;
        float dy = y[j] - yi;

        float r2 = dx * dx + dy * dy + d_params.softening;
        float inv_r = rsqrtf(r2);          // 1 / r
        float inv_r3 = inv_r * inv_r * inv_r; // 1 / r^3

        float qj = q[j];

        // Coulomb force: k_e * qi * qj / r^2 * r_hat
        float s = d_params.k_e * qi * qj * inv_r3;
        fx_i += s * dx;
        fy_i += s * dy;
    }

    fx[i] = fx_i;
    fy[i] = fy_i;
}

// Integrate positions and velocities (semi-implicit Euler).
// vx, vy updated from forces; then x, y updated from velocities.
__global__
void integrateKernel(float *x, float *y,
                     float *vx, float *vy,
                     const float *fx, const float *fy,
                     const float *m,
                     int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float dt = d_params.dt;
    float inv_m = 1.0f / m[i];

    // velocity update
    float vxi = vx[i] + fx[i] * inv_m * dt;
    float vyi = vy[i] + fy[i] * inv_m * dt;

    // position update
    float xi = x[i] + vxi * dt;
    float yi = y[i] + vyi * dt;

    // Simple reflective boundary conditions
    float L = d_params.domain;

    if (xi < -L) { xi = -L; vxi *= -0.8f; } // damp on bounce
    if (xi >  L) { xi =  L; vxi *= -0.8f; }
    if (yi < -L) { yi = -L; vyi *= -0.8f; }
    if (yi >  L) { yi =  L; vyi *= -0.8f; }

    vx[i] = vxi;
    vy[i] = vyi;
    x[i]  = xi;
    y[i]  = yi;
}

// -------------------- Host utilities --------------------

void initParticles(float *x, float *y,
                   float *vx, float *vy,
                   float *q, float *m,
                   int N, float domain)
{
    for (int i = 0; i < N; ++i) {
        float rx = (float)rand() / RAND_MAX;
        float ry = (float)rand() / RAND_MAX;
        x[i] = (2.0f * rx - 1.0f) * domain;
        y[i] = (2.0f * ry - 1.0f) * domain;

        vx[i] = 0.0f;
        vy[i] = 0.0f;

        // Random charges in [-1, 1]
        float rq = (float)rand() / RAND_MAX;
        q[i] = 2.0f * rq - 1.0f;

        // Uniform mass for now
        m[i] = 1.0f;
    }
}

// -------------------- Main --------------------

int main(int argc, char **argv)
{
    int   N       = 4096;
    int   steps   = 1000;
    float dt      = 1e-3f;
    float k_e     = 1.0f;      // scaled Coulomb constant
    float soften  = 1e-4f;
    float domain  = 5.0f;      // positions in [-5, 5]

    if (argc >= 2) {
        N = atoi(argv[1]);
    }
    if (argc >= 3) {
        steps = atoi(argv[2]);
    }

    printf("Electrostatic N-body (GPU only)\n");
    printf("N = %d, steps = %d\n", N, steps);

    SimParams h_params;
    h_params.N         = N;
    h_params.k_e       = k_e;
    h_params.dt        = dt;
    h_params.softening = soften;
    h_params.domain    = domain;

    CUDA_CHECK(cudaMemcpyToSymbol(d_params, &h_params, sizeof(SimParams)));

    // Host allocations
    float *h_x  = (float*)malloc(N * sizeof(float));
    float *h_y  = (float*)malloc(N * sizeof(float));
    float *h_vx = (float*)malloc(N * sizeof(float));
    float *h_vy = (float*)malloc(N * sizeof(float));
    float *h_q  = (float*)malloc(N * sizeof(float));
    float *h_m  = (float*)malloc(N * sizeof(float));

    if (!h_x || !h_y || !h_vx || !h_vy || !h_q || !h_m) {
        fprintf(stderr, "Host malloc failed\n");
        return EXIT_FAILURE;
    }

    // Initialize particles on host
    srand(time(NULL));
    initParticles(h_x, h_y, h_vx, h_vy, h_q, h_m, N, domain);

    // Print first 10 particles at the start
    for (int i = 0; i < 10 && i < N; ++i) {
        printf("Particle %d: x = % .4f, y = % .4f\n", i, h_x[i], h_y[i]);
    }

    // Device allocations
    float *d_x, *d_y, *d_vx, *d_vy, *d_q, *d_m, *d_fx, *d_fy;

    CUDA_CHECK(cudaMalloc(&d_x,  N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y,  N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vx, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vy, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q,  N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_m,  N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fx, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fy, N * sizeof(float)));

    // Copy initial state to device
    CUDA_CHECK(cudaMemcpy(d_x,  h_x,  N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y,  h_y,  N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vx, h_vx, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vy, h_vy, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q,  h_q,  N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_m,  h_m,  N * sizeof(float), cudaMemcpyHostToDevice));

    // Kernel launch configuration
    int threadsPerBlock = 256;
    int blocks = (N + threadsPerBlock - 1) / threadsPerBlock;

    printf("Launching kernels with %d blocks of %d threads\n",
           blocks, threadsPerBlock);

    FILE *f = fopen("every_10_steps.csv", "w");

    // Main simulation loop (GPU only)
    for (int step = 0; step < steps; ++step) {
        // Compute forces
        computeForcesKernel<<<blocks, threadsPerBlock>>>(d_x, d_y, d_q, d_fx, d_fy, N);
        CUDA_CHECK(cudaGetLastError());

        // Integrate the Kernel
        integrateKernel<<<blocks, threadsPerBlock>>>(d_x, d_y, d_vx, d_vy, d_fx, d_fy, d_m, N);
        CUDA_CHECK(cudaGetLastError());

        // Capture a frame every 10 steps of the first 10 particles
        if (step % 10 == 0) {
            CUDA_CHECK(cudaMemcpy(h_x, d_x, N * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_y, d_y, N * sizeof(float), cudaMemcpyDeviceToHost));

            for (int i = 0; i < 10; i++) {
                fprintf(f, "%d,%d,%f,%f\n",   // frame, particle_id, x, y
                    step, i, h_x[i], h_y[i]);
            }
        }
    }

    fclose(f);

    // Copy final positions back
    CUDA_CHECK(cudaMemcpy(h_x,  d_x,  N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_y,  d_y,  N * sizeof(float), cudaMemcpyDeviceToHost));

    // Print first 10 particles for sanity to ensure a difference
    for (int i = 0; i < 10 && i < N; ++i) {
        printf("Particle %d: x = % .4f, y = % .4f\n", i, h_x[i], h_y[i]);
    }

    // Cleanup
    cudaFree(d_x); cudaFree(d_y);
    cudaFree(d_vx); cudaFree(d_vy);
    cudaFree(d_q); cudaFree(d_m);
    cudaFree(d_fx); cudaFree(d_fy);

    free(h_x); free(h_y);
    free(h_vx); free(h_vy);
    free(h_q); free(h_m);

    CUDA_CHECK(cudaDeviceReset());
    return 0;
}
