package com.youtu.graphrag.shared.treecomm

internal fun deterministicKMeans(
    points: Array<DoubleArray>,
    count: Int,
): IntArray {
    var bestLabels = IntArray(points.size)
    var bestLoss = Double.POSITIVE_INFINITY
    val stride = (points.size + 4) / 5

    repeat(5) { attempt ->
        val first = ((42L + attempt.toLong() * stride) % points.size).toInt()
        val centers = Array(count) { points[first] }
        val nearest = DoubleArray(points.size) { squaredDistance(points[it], centers[0]) }
        for (center in 1 until count) {
            var farthest = 0
            for (index in 1 until points.size) {
                if (nearest[index] > nearest[farthest]) farthest = index
            }
            centers[center] = points[farthest]
            for (index in points.indices) {
                nearest[index] = minOf(nearest[index], squaredDistance(points[index], centers[center]))
            }
        }

        var previous = IntArray(points.size) { -1 }
        for (iteration in 0 until 300) {
            val (labels, _) = assignPoints(points, centers)
            if (labels.contentEquals(previous)) break
            previous = labels
            val sums = Array(count) { DoubleArray(points[0].size) }
            val sizes = IntArray(count)
            points.forEachIndexed { index, point ->
                val group = labels[index]
                sizes[group]++
                point.indices.forEach { dimension -> sums[group][dimension] += point[dimension] }
            }
            sizes.forEachIndexed { group, size ->
                if (size > 0) centers[group] = DoubleArray(sums[group].size) { sums[group][it] / size }
            }
        }

        val (labels, loss) = assignPoints(points, centers)
        if (loss < bestLoss) {
            bestLoss = loss
            bestLabels = labels
        }
    }
    return bestLabels
}

private fun assignPoints(
    points: Array<DoubleArray>,
    centers: Array<DoubleArray>,
): Pair<IntArray, Double> {
    var loss = 0.0
    val labels =
        IntArray(points.size) { index ->
            var selected = 0
            var distance = squaredDistance(points[index], centers[0])
            for (center in 1 until centers.size) {
                val candidate = squaredDistance(points[index], centers[center])
                if (candidate < distance) {
                    selected = center
                    distance = candidate
                }
            }
            loss += distance
            selected
        }
    return labels to loss
}

private fun squaredDistance(
    left: DoubleArray,
    right: DoubleArray,
): Double {
    var distance = 0.0
    for (index in left.indices) {
        val delta = left[index] - right[index]
        distance += delta * delta
    }
    return distance
}
