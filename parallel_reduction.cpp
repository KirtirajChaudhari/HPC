/*
 * Parallel Reduction: Min, Max, Sum, Average using OpenMP
 *
 * Compile: g++ -fopenmp parallel_reduction.cpp -o parallel_reduction
 * Run:     ./parallel_reduction
 *
 * Sample Input:
 *   Enter number of elements: 6
 *   Enter elements: 3 1 7 4 9 2
 *
 * Expected Output:
 *   --- Sequential ---
 *   Min: 1  Max: 9  Sum: 26  Avg: 4.33333
 *   Time: 0.000002 s
 *
 *   --- Parallel ---
 *   Min: 1  Max: 9  Sum: 26  Avg: 4.33333
 *   Time: 0.000001 s
 */

#include <iostream>
#include <vector>
#include <climits>
#include <omp.h>
using namespace std;

int main() {
    int n;
    cout << "Enter number of elements: ";
    cin >> n;

    vector<int> a(n);
    cout << "Enter elements: ";
    for (int& x : a) cin >> x;

    double t1, t2;

    // ── Sequential ──────────────────────────────────────────────
    t1 = omp_get_wtime();

    int sMin = a[0], sMax = a[0], sSum = 0;
    for (int x : a) {
        if (x < sMin) sMin = x;
        if (x > sMax) sMax = x;
        sSum += x;
    }

    t2 = omp_get_wtime();
    cout << "\n--- Sequential ---\n";
    cout << "Min: " << sMin << "  Max: " << sMax
         << "  Sum: " << sSum << "  Avg: " << (double)sSum / n << "\n";
    cout << "Time: " << t2 - t1 << " s\n";

    // ── Parallel ────────────────────────────────────────────────
    t1 = omp_get_wtime();

    int pMin = a[0], pMax = a[0], pSum = 0;
    #pragma omp parallel for reduction(min:pMin) reduction(max:pMax) reduction(+:pSum)
    for (int i = 0; i < n; i++) {
        if (a[i] < pMin) pMin = a[i];
        if (a[i] > pMax) pMax = a[i];
        pSum += a[i];
    }

    t2 = omp_get_wtime();
    cout << "\n--- Parallel ---\n";
    cout << "Min: " << pMin << "  Max: " << pMax
         << "  Sum: " << pSum << "  Avg: " << (double)pSum / n << "\n";
    cout << "Time: " << t2 - t1 << " s\n";

    return 0;
}
