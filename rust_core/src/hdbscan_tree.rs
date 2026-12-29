use std::collections::{BTreeSet, VecDeque};

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const INFTY: f64 = f64::INFINITY;

#[derive(Clone, Copy)]
struct Edge {
    parent: i64,
    child: i64,
    lambda: f64,
    size: i64,
}

fn bfs_from_hierarchy(hierarchy: &[f64], dim: usize, bfs_root: i64) -> Vec<i64> {
    let max_node = (2 * dim) as i64;
    let num_points = max_node - dim as i64 + 1;
    let mut result = Vec::new();
    let mut to_process = vec![bfs_root];
    while !to_process.is_empty() {
        result.extend(to_process.iter().copied());
        to_process = to_process
            .iter()
            .filter(|&&node| node >= num_points)
            .map(|&node| node - num_points)
            .collect();
        if !to_process.is_empty() {
            let mut children = Vec::with_capacity(to_process.len() * 2);
            for row in to_process {
                let base = row as usize * 4;
                children.push(hierarchy[base] as i64);
                children.push(hierarchy[base + 1] as i64);
            }
            to_process = children;
        }
    }
    result
}

fn condense_tree(hierarchy: &[f64], dim: usize, min_cluster_size: i64) -> Vec<Edge> {
    let root = (2 * dim) as i64;
    let num_points = root / 2 + 1;
    let mut next_label = num_points + 1;
    let node_list = bfs_from_hierarchy(hierarchy, dim, root);
    let mut relabel = vec![0_i64; root as usize + 1];
    relabel[root as usize] = num_points;
    let mut ignore = vec![0_u8; root as usize + 1];
    let mut result = Vec::new();

    for node in node_list {
        if ignore[node as usize] != 0 || node < num_points {
            continue;
        }
        let row = (node - num_points) as usize;
        let left = hierarchy[row * 4] as i64;
        let right = hierarchy[row * 4 + 1] as i64;
        let distance = hierarchy[row * 4 + 2];
        let lambda = if distance > 0.0 {
            1.0 / distance
        } else {
            INFTY
        };
        let left_count = if left >= num_points {
            hierarchy[(left - num_points) as usize * 4 + 3] as i64
        } else {
            1
        };
        let right_count = if right >= num_points {
            hierarchy[(right - num_points) as usize * 4 + 3] as i64
        } else {
            1
        };
        let parent_label = relabel[node as usize];
        if left_count >= min_cluster_size && right_count >= min_cluster_size {
            relabel[left as usize] = next_label;
            next_label += 1;
            result.push(Edge {
                parent: parent_label,
                child: relabel[left as usize],
                lambda,
                size: left_count,
            });
            relabel[right as usize] = next_label;
            next_label += 1;
            result.push(Edge {
                parent: parent_label,
                child: relabel[right as usize],
                lambda,
                size: right_count,
            });
        } else if left_count < min_cluster_size && right_count < min_cluster_size {
            for sub_node in bfs_from_hierarchy(hierarchy, dim, left) {
                if sub_node < num_points {
                    result.push(Edge {
                        parent: parent_label,
                        child: sub_node,
                        lambda,
                        size: 1,
                    });
                }
                ignore[sub_node as usize] = 1;
            }
            for sub_node in bfs_from_hierarchy(hierarchy, dim, right) {
                if sub_node < num_points {
                    result.push(Edge {
                        parent: parent_label,
                        child: sub_node,
                        lambda,
                        size: 1,
                    });
                }
                ignore[sub_node as usize] = 1;
            }
        } else if left_count < min_cluster_size {
            relabel[right as usize] = parent_label;
            for sub_node in bfs_from_hierarchy(hierarchy, dim, left) {
                if sub_node < num_points {
                    result.push(Edge {
                        parent: parent_label,
                        child: sub_node,
                        lambda,
                        size: 1,
                    });
                }
                ignore[sub_node as usize] = 1;
            }
        } else {
            relabel[left as usize] = parent_label;
            for sub_node in bfs_from_hierarchy(hierarchy, dim, right) {
                if sub_node < num_points {
                    result.push(Edge {
                        parent: parent_label,
                        child: sub_node,
                        lambda,
                        size: 1,
                    });
                }
                ignore[sub_node as usize] = 1;
            }
        }
    }
    result
}

struct Stability {
    smallest_cluster: i64,
    values: Vec<f64>,
}

fn compute_stability(edges: &[Edge]) -> Option<Stability> {
    if edges.is_empty() {
        return None;
    }
    let smallest_cluster = edges.iter().map(|edge| edge.parent).min().unwrap();
    let max_parent = edges.iter().map(|edge| edge.parent).max().unwrap();
    let mut largest_child = edges.iter().map(|edge| edge.child).max().unwrap();
    if largest_child < smallest_cluster {
        largest_child = smallest_cluster;
    }
    let num_clusters = (max_parent - smallest_cluster + 1) as usize;

    let mut pairs: Vec<(i64, f64)> = edges.iter().map(|edge| (edge.child, edge.lambda)).collect();
    pairs.sort_unstable_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| left.1.total_cmp(&right.1))
    });
    let mut births = vec![f64::NAN; largest_child as usize + 1];
    let mut index = 0_usize;
    while index < pairs.len() {
        let child = pairs[index].0;
        let mut min_lambda = pairs[index].1;
        index += 1;
        while index < pairs.len() && pairs[index].0 == child {
            if pairs[index].1 < min_lambda {
                min_lambda = pairs[index].1;
            }
            index += 1;
        }
        births[child as usize] = min_lambda;
    }
    births[smallest_cluster as usize] = 0.0;

    let mut values = vec![0.0_f64; num_clusters];
    for edge in edges {
        let result_index = (edge.parent - smallest_cluster) as usize;
        values[result_index] +=
            (edge.lambda - births[edge.parent as usize]) * edge.size as f64;
    }
    Some(Stability {
        smallest_cluster,
        values,
    })
}

fn max_lambdas(edges: &[Edge], min_size: i64) -> Vec<f64> {
    if edges.is_empty() {
        return vec![0.0; min_size.max(1) as usize];
    }
    let largest_parent = edges.iter().map(|edge| edge.parent).max().unwrap();
    let largest_size = largest_parent.max(min_size) as usize + 1;
    let mut pairs: Vec<(i64, f64)> = edges.iter().map(|edge| (edge.parent, edge.lambda)).collect();
    pairs.sort_unstable_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| left.1.total_cmp(&right.1))
    });
    let mut deaths = vec![0.0_f64; largest_size];
    let mut index = 0_usize;
    while index < pairs.len() {
        let parent = pairs[index].0;
        let mut max_lambda = pairs[index].1;
        index += 1;
        while index < pairs.len() && pairs[index].0 == parent {
            if pairs[index].1 > max_lambda {
                max_lambda = pairs[index].1;
            }
            index += 1;
        }
        deaths[parent as usize] = max_lambda;
    }
    deaths
}

struct UnionFind {
    parent: Vec<i64>,
    rank: Vec<i64>,
    is_component: Vec<u8>,
}

impl UnionFind {
    fn new(size: usize) -> Self {
        Self {
            parent: (0..size as i64).collect(),
            rank: vec![0_i64; size],
            is_component: vec![1_u8; size],
        }
    }

    fn find(&mut self, value: i64) -> i64 {
        let index = value as usize;
        let parent = self.parent[index];
        if parent != value {
            let root = self.find(parent);
            self.parent[index] = root;
            self.is_component[index] = 0;
        }
        self.parent[index]
    }

    fn union(&mut self, left: i64, right: i64) {
        let left_root = self.find(left);
        let right_root = self.find(right);
        if self.rank[left_root as usize] < self.rank[right_root as usize] {
            self.parent[left_root as usize] = right_root;
        } else if self.rank[left_root as usize] > self.rank[right_root as usize] {
            self.parent[right_root as usize] = left_root;
        } else {
            self.parent[right_root as usize] = left_root;
            self.rank[left_root as usize] += 1;
        }
    }
}

struct ClusterTree {
    edges: Vec<Edge>,
    children: Vec<Vec<i64>>,
    parent_by_child: Vec<i64>,
    lambda_by_child: Vec<f64>,
    root: i64,
}

fn build_cluster_tree(edges: &[Edge], max_id: i64) -> ClusterTree {
    let mut cluster_edges = Vec::new();
    let mut children = vec![Vec::new(); max_id as usize + 1];
    let mut parent_by_child = vec![-1_i64; max_id as usize + 1];
    let mut lambda_by_child = vec![f64::NAN; max_id as usize + 1];
    for edge in edges {
        if edge.size > 1 {
            cluster_edges.push(*edge);
            let child_index = edge.child as usize;
            children[edge.parent as usize].push(edge.child);
            if parent_by_child[child_index] == -1 {
                parent_by_child[child_index] = edge.parent;
                lambda_by_child[child_index] = edge.lambda;
            }
        }
    }
    let root = cluster_edges
        .iter()
        .map(|edge| edge.parent)
        .min()
        .unwrap_or(-1);
    ClusterTree {
        edges: cluster_edges,
        children,
        parent_by_child,
        lambda_by_child,
        root,
    }
}

fn collect_leaves(children: &[Vec<i64>], current: i64, output: &mut Vec<i64>) {
    let child_list = &children[current as usize];
    if child_list.is_empty() {
        output.push(current);
    } else {
        for &child in child_list {
            collect_leaves(children, child, output);
        }
    }
}

fn bfs_cluster_tree(children: &[Vec<i64>], root: i64) -> Vec<i64> {
    let mut result = Vec::new();
    let mut queue = VecDeque::new();
    queue.push_back(root);
    while let Some(node) = queue.pop_front() {
        result.push(node);
        for &child in &children[node as usize] {
            queue.push_back(child);
        }
    }
    result
}

fn traverse_upwards(
    leaf: i64,
    cluster_tree: &ClusterTree,
    epsilon: f64,
    allow_single_cluster: bool,
) -> i64 {
    let mut current = leaf;
    loop {
        let parent = cluster_tree.parent_by_child[current as usize];
        if parent == cluster_tree.root {
            return if allow_single_cluster { parent } else { current };
        }
        let parent_eps = 1.0 / cluster_tree.lambda_by_child[parent as usize];
        if parent_eps > epsilon {
            return parent;
        }
        current = parent;
    }
}

fn epsilon_search(
    leaves: &[i64],
    cluster_tree: &ClusterTree,
    epsilon: f64,
    allow_single_cluster: bool,
) -> BTreeSet<i64> {
    let mut selected = BTreeSet::new();
    let mut processed = BTreeSet::new();
    for &leaf in leaves {
        let eps = 1.0 / cluster_tree.lambda_by_child[leaf as usize];
        if eps < epsilon {
            if !processed.contains(&leaf) {
                let epsilon_child =
                    traverse_upwards(leaf, cluster_tree, epsilon, allow_single_cluster);
                selected.insert(epsilon_child);
                for sub_node in bfs_cluster_tree(&cluster_tree.children, epsilon_child) {
                    if sub_node != epsilon_child {
                        processed.insert(sub_node);
                    }
                }
            }
        } else {
            selected.insert(leaf);
        }
    }
    selected
}

fn do_labelling(
    edges: &[Edge],
    root_cluster: i64,
    clusters: &[i64],
    in_clusters: &[bool],
    label_of_cluster: &[i64],
    allow_single_cluster: bool,
    epsilon: f64,
    match_reference: bool,
    max_id: i64,
) -> Vec<i64> {
    let mut labels = vec![-1_i64; root_cluster as usize];
    let mut union_find = UnionFind::new(max_id as usize + 1);
    for edge in edges {
        if !in_clusters[edge.child as usize] {
            union_find.union(edge.parent, edge.child);
        }
    }

    let mut lambda_by_child = vec![f64::NAN; max_id as usize + 1];
    let mut max_lambda_parent = vec![f64::NEG_INFINITY; max_id as usize + 1];
    for edge in edges {
        let child_index = edge.child as usize;
        if lambda_by_child[child_index].is_nan() {
            lambda_by_child[child_index] = edge.lambda;
        }
        let parent_index = edge.parent as usize;
        if edge.lambda > max_lambda_parent[parent_index] {
            max_lambda_parent[parent_index] = edge.lambda;
        }
    }

    let root_label = label_of_cluster[root_cluster as usize];
    for point in 0..root_cluster {
        let cluster = union_find.find(point);
        if cluster < root_cluster {
            labels[point as usize] = -1;
        } else if cluster == root_cluster {
            if clusters.len() == 1 && allow_single_cluster && root_label >= 0 {
                if epsilon != 0.0 {
                    if lambda_by_child[point as usize] >= 1.0 / epsilon {
                        labels[point as usize] = root_label;
                    } else {
                        labels[point as usize] = -1;
                    }
                } else if lambda_by_child[point as usize] >= max_lambda_parent[root_cluster as usize]
                {
                    labels[point as usize] = root_label;
                } else {
                    labels[point as usize] = -1;
                }
            } else {
                labels[point as usize] = -1;
            }
        } else if match_reference {
            let point_lambda = lambda_by_child[point as usize];
            let cluster_lambda = lambda_by_child[cluster as usize];
            if point_lambda > cluster_lambda {
                labels[point as usize] = label_of_cluster[cluster as usize];
            } else {
                labels[point as usize] = -1;
            }
        } else {
            labels[point as usize] = label_of_cluster[cluster as usize];
        }
    }
    labels
}

fn get_probabilities(edges: &[Edge], clusters: &[i64], labels: &[i64], root_cluster: i64, max_id: i64) -> Vec<f64> {
    let deaths = max_lambdas(edges, max_id);
    let mut result = vec![0.0_f64; labels.len()];
    for edge in edges {
        let point = edge.child;
        if point >= root_cluster {
            continue;
        }
        let label = labels[point as usize];
        if label < 0 {
            continue;
        }
        let cluster = clusters[label as usize];
        let max_lambda = deaths[cluster as usize];
        if max_lambda == 0.0 || !edge.lambda.is_finite() {
            result[point as usize] = 1.0;
        } else {
            let value = if edge.lambda < max_lambda {
                edge.lambda
            } else {
                max_lambda
            };
            result[point as usize] = value / max_lambda;
        }
    }
    result
}

fn get_clusters(
    edges: &[Edge],
    stability: &Stability,
    method: &str,
    allow_single_cluster: bool,
    match_reference: bool,
    epsilon: f64,
    mut max_cluster_size: i64,
    epsilon_max: f64,
) -> PyResult<(Vec<i64>, Vec<f64>, Vec<f64>)> {
    if !matches!(method, "eom" | "leaf") {
        return Err(PyValueError::new_err(
            "Invalid Cluster Selection Method, expected eom or leaf",
        ));
    }
    let smallest_cluster = stability.smallest_cluster;
    let max_parent = smallest_cluster + stability.values.len() as i64 - 1;
    let max_child = edges.iter().map(|edge| edge.child).max().unwrap_or(0);
    let max_id = max_parent.max(max_child);
    let mut stability_values = stability.values.clone();
    let cluster_tree = build_cluster_tree(edges, max_id);

    let mut node_list = Vec::new();
    for node in (smallest_cluster..=max_parent).rev() {
        if !allow_single_cluster && node == smallest_cluster {
            continue;
        }
        node_list.push(node);
    }

    let mut num_points = -1_i64;
    for edge in edges {
        if edge.size == 1 && edge.child > num_points {
            num_points = edge.child;
        }
    }
    if num_points < 0 {
        return Err(PyValueError::new_err(
            "condensed tree has no single-point entries",
        ));
    }
    num_points += 1;

    let max_lambda = edges
        .iter()
        .map(|edge| edge.lambda)
        .fold(f64::NEG_INFINITY, f64::max);
    if max_cluster_size <= 0 {
        max_cluster_size = num_points + 1;
    }

    let mut cluster_sizes = vec![0_i64; max_id as usize + 1];
    let mut node_eps = vec![0.0_f64; max_id as usize + 1];
    for edge in &cluster_tree.edges {
        cluster_sizes[edge.child as usize] = edge.size;
        node_eps[edge.child as usize] = 1.0 / edge.lambda;
    }
    if allow_single_cluster {
        let root = node_list[node_list.len() - 1];
        let mut total_size = 0_i64;
        for edge in &cluster_tree.edges {
            if edge.parent == root {
                total_size += edge.size;
            }
        }
        cluster_sizes[root as usize] = total_size;
        let mut max_eps = f64::NEG_INFINITY;
        for edge in edges {
            let value = 1.0 / edge.lambda;
            if value > max_eps {
                max_eps = value;
            }
        }
        node_eps[root as usize] = max_eps;
    }

    let mut is_cluster = vec![false; max_id as usize + 1];
    let mut present = vec![false; max_id as usize + 1];
    let mut keys = Vec::new();
    for &node in &node_list {
        is_cluster[node as usize] = true;
        present[node as usize] = true;
        keys.push(node);
    }

    if method == "eom" {
        for &node in &node_list {
            let mut subtree_stability = 0.0_f64;
            for edge in &cluster_tree.edges {
                if edge.parent == node {
                    subtree_stability += stability_values[(edge.child - smallest_cluster) as usize];
                }
            }
            let node_stability = stability_values[(node - smallest_cluster) as usize];
            if subtree_stability > node_stability
                || cluster_sizes[node as usize] > max_cluster_size
                || node_eps[node as usize] > epsilon_max
            {
                is_cluster[node as usize] = false;
                stability_values[(node - smallest_cluster) as usize] = subtree_stability;
            } else {
                let descendants = bfs_cluster_tree(&cluster_tree.children, node);
                for sub_node in descendants {
                    if sub_node != node {
                        if !present[sub_node as usize] {
                            present[sub_node as usize] = true;
                            keys.push(sub_node);
                        }
                        is_cluster[sub_node as usize] = false;
                    }
                }
            }
        }
        if epsilon != 0.0 && !cluster_tree.edges.is_empty() {
            let eom_clusters: Vec<i64> = keys
                .iter()
                .copied()
                .filter(|&id| is_cluster[id as usize])
                .collect();
            let selected = if eom_clusters.len() == 1 && eom_clusters[0] == cluster_tree.root {
                if allow_single_cluster {
                    vec![eom_clusters[0]]
                } else {
                    Vec::new()
                }
            } else {
                let selected_set =
                    epsilon_search(&eom_clusters, &cluster_tree, epsilon, allow_single_cluster);
                selected_set.into_iter().collect()
            };
            let selected_set: BTreeSet<i64> = selected.into_iter().collect();
            for &cluster in &keys {
                is_cluster[cluster as usize] = selected_set.contains(&cluster);
            }
        }
    } else {
        let mut leaves = Vec::new();
        if !cluster_tree.edges.is_empty() {
            collect_leaves(&cluster_tree.children, cluster_tree.root, &mut leaves);
        }
        if leaves.is_empty() {
            for &cluster in &keys {
                is_cluster[cluster as usize] = false;
            }
            let root = edges.iter().map(|edge| edge.parent).min().unwrap();
            if !present[root as usize] {
                present[root as usize] = true;
                keys.push(root);
            }
            is_cluster[root as usize] = true;
        }
        let selected_set: BTreeSet<i64> = if epsilon != 0.0 {
            epsilon_search(&leaves, &cluster_tree, epsilon, allow_single_cluster)
        } else {
            leaves.into_iter().collect()
        };
        for &cluster in &keys {
            is_cluster[cluster as usize] = selected_set.contains(&cluster);
        }
    }

    let mut clusters: Vec<i64> = keys
        .iter()
        .copied()
        .filter(|&cluster| is_cluster[cluster as usize])
        .collect();
    clusters.sort_unstable();
    clusters.dedup();
    let mut in_clusters = vec![false; max_id as usize + 1];
    let mut label_of_cluster = vec![-1_i64; max_id as usize + 1];
    for (index, &cluster) in clusters.iter().enumerate() {
        in_clusters[cluster as usize] = true;
        label_of_cluster[cluster as usize] = index as i64;
    }

    let labels = do_labelling(
        edges,
        smallest_cluster,
        &clusters,
        &in_clusters,
        &label_of_cluster,
        allow_single_cluster,
        epsilon,
        match_reference,
        max_id,
    );
    let probabilities = get_probabilities(edges, &clusters, &labels, smallest_cluster, max_id);
    let mut stabilities = vec![0.0_f64; clusters.len()];
    let mut counts = vec![0_i64; clusters.len()];
    for &label in &labels {
        if label >= 0 {
            counts[label as usize] += 1;
        }
    }
    for index in 0..clusters.len() {
        let cluster = clusters[index];
        let cluster_size = counts[index];
        if max_lambda.is_infinite() || max_lambda == 0.0 || cluster_size == 0 {
            stabilities[index] = 1.0;
        } else {
            stabilities[index] =
                stability_values[(cluster - smallest_cluster) as usize]
                    / (cluster_size as f64 * max_lambda);
        }
    }

    Ok((labels, probabilities, stabilities))
}

#[pyfunction]
#[pyo3(signature = (
    single_linkage_tree,
    min_cluster_size,
    cluster_selection_method,
    allow_single_cluster,
    match_reference_implementation,
    cluster_selection_epsilon,
    max_cluster_size,
    cluster_selection_epsilon_max
))]
pub fn hdbscan_tree<'py>(
    py: Python<'py>,
    single_linkage_tree: PyReadonlyArray2<'py, f64>,
    min_cluster_size: i64,
    cluster_selection_method: &str,
    allow_single_cluster: bool,
    match_reference_implementation: bool,
    cluster_selection_epsilon: f64,
    max_cluster_size: i64,
    cluster_selection_epsilon_max: f64,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let view = single_linkage_tree.as_array();
    let dim = view.nrows();
    let cols = view.ncols();
    if cols != 4 {
        return Err(PyValueError::new_err(
            "single linkage tree must have four columns",
        ));
    }
    let hierarchy = single_linkage_tree
        .as_slice()
        .map_err(|err| PyValueError::new_err(format!("hierarchy must be contiguous: {err}")))?;
    let edges = condense_tree(hierarchy, dim, min_cluster_size);
    let Some(stability) = compute_stability(&edges) else {
        return Ok((
            Vec::<i64>::new().into_pyarray_bound(py),
            Vec::<f64>::new().into_pyarray_bound(py),
            Vec::<f64>::new().into_pyarray_bound(py),
            Vec::<i64>::new().into_pyarray_bound(py),
            Vec::<i64>::new().into_pyarray_bound(py),
            Vec::<f64>::new().into_pyarray_bound(py),
            Vec::<i64>::new().into_pyarray_bound(py),
        ));
    };
    let (labels, probabilities, stabilities) = get_clusters(
        &edges,
        &stability,
        cluster_selection_method,
        allow_single_cluster,
        match_reference_implementation,
        cluster_selection_epsilon,
        max_cluster_size,
        cluster_selection_epsilon_max,
    )?;
    let parents: Vec<i64> = edges.iter().map(|edge| edge.parent).collect();
    let children: Vec<i64> = edges.iter().map(|edge| edge.child).collect();
    let lambdas: Vec<f64> = edges.iter().map(|edge| edge.lambda).collect();
    let sizes: Vec<i64> = edges.iter().map(|edge| edge.size).collect();
    Ok((
        labels.into_pyarray_bound(py),
        probabilities.into_pyarray_bound(py),
        stabilities.into_pyarray_bound(py),
        parents.into_pyarray_bound(py),
        children.into_pyarray_bound(py),
        lambdas.into_pyarray_bound(py),
        sizes.into_pyarray_bound(py),
    ))
}

#[pyfunction]
pub fn hdbscan_outlier_scores<'py>(
    py: Python<'py>,
    parent: PyReadonlyArray1<'py, i64>,
    child: PyReadonlyArray1<'py, i64>,
    lambda_val: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let parents = parent
        .as_slice()
        .map_err(|err| PyValueError::new_err(format!("parent must be contiguous: {err}")))?;
    let children = child
        .as_slice()
        .map_err(|err| PyValueError::new_err(format!("child must be contiguous: {err}")))?;
    let lambdas = lambda_val
        .as_slice()
        .map_err(|err| PyValueError::new_err(format!("lambda_val must be contiguous: {err}")))?;
    if parents.len() != children.len() || parents.len() != lambdas.len() {
        return Err(PyValueError::new_err(
            "condensed tree arrays must have equal lengths",
        ));
    }
    if parents.is_empty() {
        return Ok(Vec::<f64>::new().into_pyarray_bound(py));
    }
    let max_parent = parents.iter().copied().max().unwrap();
    let max_child = children.iter().copied().max().unwrap();
    let largest = max_parent.max(max_child);
    let edges: Vec<Edge> = (0..parents.len())
        .map(|index| Edge {
            parent: parents[index],
            child: children[index],
            lambda: lambdas[index],
            size: 0,
        })
        .collect();
    let mut deaths = max_lambdas(&edges, largest);
    let root_cluster = parents.iter().copied().min().unwrap();
    for index in (0..edges.len()).rev() {
        let cluster = edges[index].child as usize;
        let parent_id = edges[index].parent as usize;
        if deaths[cluster] > deaths[parent_id] {
            deaths[parent_id] = deaths[cluster];
        }
    }
    let mut result = vec![0.0_f64; root_cluster as usize];
    for edge in &edges {
        let point = edge.child;
        if point >= root_cluster {
            continue;
        }
        let cluster = edge.parent as usize;
        let lambda_max = deaths[cluster];
        if lambda_max == 0.0 || !edge.lambda.is_finite() {
            result[point as usize] = 0.0;
        } else {
            result[point as usize] = (lambda_max - edge.lambda) / lambda_max;
        }
    }
    Ok(result.into_pyarray_bound(py))
}
