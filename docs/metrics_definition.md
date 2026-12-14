# M1 Metrics & Mathematical Definitions

Every mesh is evaluated across **7 decoupled dimensions** rather than collapsed into a single composite score. A watertight, self-intersection-free mesh can still be geometrically wrong (e.g., rounding off a missing cube corner), so every dimension is reported separately.

---

## 1. Topological Validity (Hand-Implemented, Cross-Checked vs. `libigl` & `trimesh`)

Let $M = (V, F)$ be a triangle mesh with $|V|$ total vertices, $|V_{\text{used}}|$ referenced vertices, $|E|$ unique undirected edges, and $|F|$ faces.

* **Undirected Edge Incidence**: Each face $(a, b, c)$ contributes directed half-edges $(a,b), (b,c), (c,a)$ mapped to canonical undirected keys $(\min(u,v), \max(u,v))$.
* **Non-Manifold Edges** ($N_{\text{nm-e}}$): Undirected edges incident to $> 2$ faces.
* **Inconsistent Orientation Seams** ($N_{\text{flip}}$): Undirected edges incident to $2$ faces whose two directed half-edges share the *same* direction $(u, v) = (u', v')$.
* **Boundary Edges & Loops**: Undirected edges with incidence $1$, traced into ordered directed cycles.
* **Non-Manifold Vertices** ($N_{\text{nm-v}}$): Exact link-graph test. For a referenced vertex $v$, its link graph consists of opposite edges $(a,b)$ across all triangles incident to $v$. Vertex $v$ is combinatorially manifold iff every vertex in its link has degree $\le 2$ and the link has exactly $1$ connected component (catches pinch vertices missed by edge-incidence checks alone).
* **Duplicate Faces**: Faces sharing identical sorted vertex triples (both same-orientation and reversed).
* **Euler Characteristic & Genus**:
  $$\chi = |V_{\text{used}}| - |E| + |F|$$
  For a single closed, orientable, manifold connected component, genus $g = (2 - \chi)/2$.

---

## 2. Geometric Validity

* **Degenerate Faces** ($N_{\text{deg}}$): Triangles with repeated vertex indices OR area $A_f = \frac{1}{2}\|(v_1 - v_0) \times (v_2 - v_0)\|_2 \le \epsilon_{\text{area}}$ ($\epsilon_{\text{area}} = 10^{-12}$).
* **Self-Intersecting Faces** ($N_{\text{si}}$): Exact double-precision (`float64`) AABB sweep-and-prune triangle–triangle intersection test handling $0, 1, 2, 3$ shared vertices (including coplanar 2D SAT overlap and $180^\circ$ edge fold-overs).
  * *Engineering note*: We discovered and verified that `PyMeshLab` (`VCG`) stores vertices internally in `float32` and produces false-positive coplanar self-intersections on rotated flat subdivided grids (`0` unrotated vs. `32` after rigid 3D rotation). Our `exact_aabb_float64` backend is strictly invariant to rigid 3D rotations while keeping `pymeshlab` available as an optional secondary backend.
* **Coincident Vertices (Diagnostic Only)**: Vertex pairs within Euclidean tolerance $10^{-7}$. Reported strictly as an **ambiguous warning** (never auto-welded in Audit) because valid assets may split vertices at UV/normal seams.

---

## 3. Discrete Differential Geometry Operators (Hand-Implemented, Cross-Checked vs. `libigl`)

* **Uniform Laplacian** ($L_{\text{unif}}$): Symmetric negative semi-definite CSR matrix with $(L_{\text{unif}})_{ij} = 1$ for edge $(i, j)$ and $(L_{\text{unif}})_{ii} = -\deg(i)$.
* **Cotangent Laplacian** ($L_{\text{cot}}$) & **Barycentric Mass Matrix** ($M$):
  $$(L_{\text{cot}})_{ij} = \frac{1}{2}(\cot\alpha_{ij} + \cot\beta_{ij}) \quad (i \neq j), \qquad (L_{\text{cot}})_{ii} = -\sum_{j \neq i}(L_{\text{cot}})_{ij}$$
  $$M_{ii} = \frac{1}{3}\sum_{f \ni i} A_f$$
  Cross-validated against `igl.cotmatrix` and `igl.massmatrix(..., BARYCENTRIC)` to tolerance $< 10^{-10}$.

---

## 4. Geometric Accuracy (Ground-Truth Benchmarks Only)

Using uniform area-weighted sampling ($N = 20{,}000$ points) and exact point-to-triangle distance via `igl.point_mesh_squared_distance`:

* **Point-to-Surface** (`pred -> gt` and `gt -> pred`): Mean, RMS, 95th percentile, and Max.
* **Chamfer Distance ($L_1$)**: $\frac{1}{2}\left(\mathbb{E}_{x \sim S_{\text{pred}}}[d(x, S_{\text{gt}})] + \mathbb{E}_{y \sim S_{\text{gt}}}[d(y, S_{\text{pred}})]\right)$.
* **Hausdorff Distance**: $\max(\max d_{\text{pred}\to\text{gt}}, \max d_{\text{gt}\to\text{pred}})$.
* **Targeted Missing-Region Error**: Point-to-Surface error restricted strictly to `gt_missing_face_mask` (prevents large untouched regions from diluting hole-filling errors).
* **Normal Consistency**: Oriented and unoriented angular deviation (degrees) between sampled predicted face normals and nearest GT face normals.

---

## 5. Feature Preservation

* **Dihedral Angle**: For every interior manifold edge shared by faces $(f_1, f_2)$ with unit normals $(n_1, n_2)$:
  $$\theta_e = \arccos(\operatorname{clip}(n_1 \cdot n_2, -1, 1)) \in [0^\circ, 180^\circ]$$
* **Sharp Edges**: Interior manifold edges with $\theta_e \ge 30^\circ$.
* **Sharp-Edge Chamfer / Hausdorff**: Dense point sampling along extracted sharp-edge polylines on predicted vs. GT meshes.

---

## 6. Mesh Quality

* **Minimum / Maximum Interior Angle** per triangle (degrees), reporting min, p05, median, mean, and fraction $< 15^\circ$.
* **Normalized Aspect Ratio**:
  $$\operatorname{AR} = \frac{R}{2r} = \frac{abc}{8(s-a)(s-b)(s-c)} \ge 1.0$$
  Equal to $1.0$ for an equilateral triangle.
* **Edge Length Distribution**: min, median, mean, max.

---

## 7. Modification Locality & Compute Cost

* **Protected Vertex Displacement**: Max and mean $\|v'_i - v_i\|_2$ on `damaged_protected_vertex_mask` (strictly $0.0$ for minimal-intrusion local repair).
* **Protected Surface Drift**: Representation-independent Point-to-Surface drift on `damaged_protected_face_mask` (valid even if topology or vertex indexing changes).
* **Protected Connectivity Preservation Ratio**: Fraction of protected original triangles preserved identically.
* **Clean No-Op Check**: On `test_clean_noop` (defect-free meshes), Audit must report `needs_repair=False`, and future repair algorithms must produce zero unintended modification.
* **Compute Cost**: Wall-clock runtime (ms), memory/VRAM, and parameter count (for M3).
