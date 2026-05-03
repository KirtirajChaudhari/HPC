/*
 * Parallel Bubble Sort & Merge Sort using OpenMP
 *
 * Compile: g++ -fopenmp parallel_sort.cpp -o parallel_sort
 * Run:     ./parallel_sort
 *
 * Sample Input:
 *   Enter number of elements: 8
 *   Enter elements: 64 34 25 12 22 11 90 5
 *
 * Expected Output:
 *   --- Bubble Sort ---
 *   Sequential Time: 0.000012 s  Sorted: 5 11 12 22 25 34 64 90
 *   Parallel   Time: 0.000008 s  Sorted: 5 11 12 22 25 34 64 90
 *
 *   --- Merge Sort ---
 *   Sequential Time: 0.000005 s  Sorted: 5 11 12 22 25 34 64 90
 *   Parallel   Time: 0.000003 s  Sorted: 5 11 12 22 25 34 64 90
 */

#include <iostream>
#include <vector>
#include <omp.h>
using namespace std;

// ─── Bubble Sort ────────────────────────────────────────────────────────────

void seqBubble(vector<int>& a) {
    int n = a.size();
    for (int i = 0; i < n - 1; i++)
        for (int j = 0; j < n - i - 1; j++)
            if (a[j] > a[j + 1]) swap(a[j], a[j + 1]);
}

// Odd-Even Transposition Sort (parallelisable bubble sort)
void parBubble(vector<int>& a) {
    int n = a.size();
    for (int i = 0; i < n; i++) {
        int phase = i % 2;
        #pragma omp parallel for
        for (int j = phase; j < n - 1; j += 2)
            if (a[j] > a[j + 1]) swap(a[j], a[j + 1]);
    }
}

// ─── Merge Sort ─────────────────────────────────────────────────────────────

void merge(vector<int>& a, int l, int m, int r) {
    vector<int> L(a.begin() + l, a.begin() + m + 1);
    vector<int> R(a.begin() + m + 1, a.begin() + r + 1);
    int i = 0, j = 0, k = l;
    while (i < (int)L.size() && j < (int)R.size())
        a[k++] = (L[i] <= R[j]) ? L[i++] : R[j++];
    while (i < (int)L.size()) a[k++] = L[i++];
    while (j < (int)R.size()) a[k++] = R[j++];
}

void seqMerge(vector<int>& a, int l, int r) {
    if (l >= r) return;
    int m = (l + r) / 2;
    seqMerge(a, l, m);
    seqMerge(a, m + 1, r);
    merge(a, l, m, r);
}

void parMerge(vector<int>& a, int l, int r, int depth = 0) {
    if (l >= r) return;
    int m = (l + r) / 2;
    if (depth < 4) {
        #pragma omp task
        parMerge(a, l, m, depth + 1);
        #pragma omp task
        parMerge(a, m + 1, r, depth + 1);
        #pragma omp taskwait
    } else {
        seqMerge(a, l, m);
        seqMerge(a, m + 1, r);
    }
    merge(a, l, m, r);
}

// ─── Utility ─────────────────────────────────────────────────────────────────

void print(const vector<int>& a) {
    for (int x : a) cout << x << " ";
    cout << "\n";
}

// ─── Main ────────────────────────────────────────────────────────────────────

int main() {
    int n;
    cout << "Enter number of elements: ";
    cin >> n;

    vector<int> base(n);
    cout << "Enter elements: ";
    for (int& x : base) cin >> x;

    vector<int> a = base, b = base, c = base, d = base;
    double t1, t2;

    cout << "\n--- Bubble Sort ---\n";

    t1 = omp_get_wtime();
    seqBubble(a);
    t2 = omp_get_wtime();
    cout << "Sequential Time: " << t2 - t1 << " s  Sorted: ";
    print(a);

    t1 = omp_get_wtime();
    parBubble(b);
    t2 = omp_get_wtime();
    cout << "Parallel   Time: " << t2 - t1 << " s  Sorted: ";
    print(b);

    cout << "\n--- Merge Sort ---\n";

    t1 = omp_get_wtime();
    seqMerge(c, 0, n - 1);
    t2 = omp_get_wtime();
    cout << "Sequential Time: " << t2 - t1 << " s  Sorted: ";
    print(c);

    t1 = omp_get_wtime();
    #pragma omp parallel
    {
        #pragma omp single
        parMerge(d, 0, n - 1);
    }
    t2 = omp_get_wtime();
    cout << "Parallel   Time: " << t2 - t1 << " s  Sorted: ";
    print(d);

    return 0;
}
