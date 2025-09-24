#include <iostream>
#include <unordered_map>
#include <vector>
#include <queue>
#include <limits>
#include <climits>

using namespace std;

class Dijkstra
{
public:
    static unordered_map<string, int> FindShortestPaths(
        const unordered_map<string, vector<pair<string, int>>> &graph,
        const string &start)
    {
        unordered_map<string, int> distances;
        priority_queue<pair<int, string>, vector<pair<int, string>>, greater<>> pq;

        for (const auto &[node, _] : graph)
        {
            distances[node] = numeric_limits<int>::max();
        }

        if (!graph.count(start))
            return distances; // or throw invalid_argument("Start node not in graph");

        distances[start] = 0;
        pq.emplace(0, start);

        while (!pq.empty())
        {
            auto [currentDistance, currentNode] = pq.top();
            pq.pop();

            if (currentDistance > distances[currentNode])
                continue;

            for (const auto &[neighbor, weight] : graph.at(currentNode))
            {
                int newDistance = currentDistance + weight;
                if (newDistance < distances[neighbor])
                {
                    distances[neighbor] = newDistance;
                    pq.emplace(newDistance, neighbor);
                }
            }
        }

        return distances;
    }
};

int main()
{
    unordered_map<string, vector<pair<string, int>>> graph = {
        {"A", {{"B", 1}, {"C", 4}}},
        {"B", {{"C", 2}, {"D", 5}}},
        {"C", {{"D", 1}}},
        {"D", {}}};

    auto distances = Dijkstra::FindShortestPaths(graph, "A");

    for (const auto &[node, distance] : distances)
    {
        cout << "Distance from A to " << node << " is " << distance << endl;
    }

    return 0;
}