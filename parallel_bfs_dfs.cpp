#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

vector<vector<int>> adj;
vector<bool> visited;

void parallelBFS(int start) {
    fill(visited.begin(), visited.end(), false);
    queue<int> q;
    visited[start] = true; q.push(start);
    cout << "BFS: ";
    while (!q.empty()) {
        int sz = q.size();
        vector<int> level(sz);
        for (int i = 0; i < sz; i++) { level[i] = q.front(); q.pop(); }

        #pragma omp parallel for
        for (int i = 0; i < sz; i++) {
            int u = level[i];
            #pragma omp critical
            cout << u << " ";
            for (int v : adj[u]) {
                #pragma omp critical
                if (!visited[v]) { visited[v] = true; q.push(v); }
            }
        }
    }
    cout << "\n";
}

void parallelDFS(int u) {
    bool go = false;
    #pragma omp critical
    { if (!visited[u]) { visited[u] = true; go = true; } }
    if (!go) return;

    #pragma omp critical
    cout << u << " ";

    for (int v : adj[u]) {
        if (!visited[v]) {
            #pragma omp task
            parallelDFS(v);
        }
    }
}

int main() {
    int V, E, u, v, s;
    cout << "V E: "; cin >> V >> E;
    adj.assign(V, {}); visited.assign(V, false);
    cout << "Enter " << E << " edges (u v):\n";
    while (E--) { cin >> u >> v; adj[u].push_back(v); adj[v].push_back(u); }
    cout << "Start: "; cin >> s;

    double t = omp_get_wtime();
    parallelBFS(s);
    cout << "BFS time: " << omp_get_wtime() - t << "s\n";

    fill(visited.begin(), visited.end(), false);
    t = omp_get_wtime();
    cout << "DFS: ";
    #pragma omp parallel
    {
        #pragma omp single
        parallelDFS(s);
    }
    cout << "\nDFS time: " << omp_get_wtime() - t << "s\n";
    return 0;
}