#include <iostream>
#include <unordered_map>
#include <vector>
#include <queue>
#include <limits>
#include <set>

using namespace std;

class Dijkstra {
public:
    static unordered_map<string, int> FindShortestPaths(
        unordered_map<string, vector<pair<string, int>>> graph, string start) 
    {
        unordered_map<string, int> distances;
        set<pair<int, string>> priorityQueue;
        unordered_set<string> visited;

        for (auto& node : graph) {
            distances[node.first] = INT_MAX;
        }

        distances[start] = 0;
        priorityQueue.insert({0, start});

        while (!priorityQueue.empty()) {
            auto [currentDistance, currentNode] = *priorityQueue.begin();
            priorityQueue.erase(priorityQueue.begin());

            if (visited.count(currentNode)) continue;
            visited.insert(currentNode);

            for (auto& [neighbor, weight] : graph[currentNode]) {
                int distance = currentDistance + weight;
                if (distance < distances[neighbor]) {
                    distances[neighbor] = distance;
                    priorityQueue.insert({distance, neighbor});
                }
            }
        }

        return distances;
    }
};

int main() {
    unordered_map<string, vector<pair<string, int>>> graph = {
        {"A", {{"B", 1}, {"C", 4}}},
        {"B", {{"C", 2}, {"D", 5}}},
        {"C", {{"D", 1}}},
        {"D", {}}
    };

    unordered_map<string, int> distances = Dijkstra::FindShortestPaths(graph, "A");

    for (const auto& [node, distance] : distances) {
        cout << "Distance from A to " << node << " is " << distance << endl;
    }

    return 0;
}