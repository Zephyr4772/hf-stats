"""What a repo was built from, and what was built on it."""

from concurrent.futures import ThreadPoolExecutor

from .client import HubClient
from .errors import HFStatsError, NotFound
from .overview import build_overview, expand
from .refs import RepoRef
from .schemas import Overview, Tree, TreeNode

MAX_DEPTH = 3
_MAX_PARENT_DEPTH = 6
_MAX_REQUESTS = 60  # for descendants, to stay well inside the rate limit


def build_tree(client: HubClient, ref: RepoRef, top: int = 5, depth: int = 1) -> Tree:
    repo = build_overview(client, ref, frozenset({"linked"}))
    root = TreeNode(id=repo.id, type=repo.type, downloads_30d=repo.downloads_30d,
                    likes=repo.likes)
    tree = Tree(root=root, top=top, depth=depth)
    if repo.type == "model":
        _model_tree(client, repo, tree)
    else:
        _usage_tree(repo, tree)
    return tree


def _model_tree(client: HubClient, repo: Overview, tree: Tree) -> None:
    lineage = repo.lineage
    tree.root.child_counts = lineage.children if lineage else {}
    if lineage and lineage.base_models:
        seen = {repo.id}
        tree.parents = _parents(client, lineage.base_models, lineage.relation, seen, 1)
    level = [tree.root]
    budget, cut, seen_children = _MAX_REQUESTS, False, {repo.id}
    for step in range(tree.depth):
        if step:  # list results carry no child counts, so ask for each model we go below
            # Keep at least half the budget for listing what those counts turn up.
            cut = cut or len(level) > budget // 2
            level = level[:budget // 2]
            budget -= len(level)
            with ThreadPoolExecutor(6) as pool:
                counts = list(pool.map(lambda n: _child_counts(client, n.id), level))
            for node, found in zip(level, counts, strict=True):
                node.child_counts = found
        jobs = [(node, relation) for node in level
                for relation, count in sorted(node.child_counts.items()) if count]
        cut = cut or len(jobs) > budget
        jobs = jobs[:budget]
        budget -= len(jobs)
        with ThreadPoolExecutor(6) as pool:
            results = list(pool.map(lambda j: _children(client, j[0].id, j[1], tree.top), jobs))
        level = []
        for (node, _), children in zip(jobs, results, strict=True):
            for child in children:
                if child.id not in seen_children:  # a merge can sit under several parents
                    seen_children.add(child.id)
                    node.children.append(child)
                    level.append(child)
    if cut:
        tree.notes.append("The tree was cut short to stay inside the Hub's rate limit.")
    tree.notes.append("Links come from what authors declare in model cards. "
                      f"Each group shows its top {tree.top} by 30-day downloads.")


def _parents(client: HubClient, ids: list[str], relation: str | None, seen: set[str],
             level: int) -> list[TreeNode]:
    nodes = []
    for repo_id in ids:
        if repo_id in seen:
            continue
        seen.add(repo_id)
        node = TreeNode(id=repo_id, relation=relation)
        nodes.append(node)
        try:
            raw = client.json(f"/api/models/{repo_id}",
                              expand("baseModels", "downloads", "likes"))
        except HFStatsError:
            continue  # private, deleted or gone: keep the name, leave its numbers unknown
        node.id = raw["id"]
        node.downloads_30d, node.likes = raw.get("downloads"), raw.get("likes")
        base = raw.get("baseModels") or {}
        above = [m["id"] for m in base.get("models") or [] if m.get("id")]
        if above and level < _MAX_PARENT_DEPTH:
            node.children = _parents(client, above, base.get("relation"), seen, level + 1)
    return nodes


def _children(client: HubClient, parent: str, relation: str, top: int) -> list[TreeNode]:
    page = client.page("/api/models", [
        ("filter", f"base_model:{relation}:{parent}"), ("sort", "downloads"),
        ("limit", str(top)), *expand("downloads", "likes")])
    return [TreeNode(id=m["id"], relation=relation, downloads_30d=m.get("downloads"),
                     likes=m.get("likes"))
            for m in page.data]


def _child_counts(client: HubClient, repo_id: str) -> dict[str, int]:
    try:
        raw = client.json(f"/api/models/{repo_id}", expand("childrenModelCount"))
    except NotFound:
        return {}
    return raw.get("childrenModelCount") or {}


def _usage_tree(repo: Overview, tree: Tree) -> None:
    """Datasets and Spaces have no parents, only things they use or are used by."""
    root = tree.root
    if repo.type == "dataset":
        for kind, linked in (("model", repo.linked_models), ("space", repo.linked_spaces)):
            if linked is None:
                tree.notes.append(f"Could not list the {kind}s using this dataset.")
                continue
            root.child_counts[f"used by {kind}s"] = linked.count.value
            if linked.count.at_least:
                tree.notes.append(f"There are more than {linked.count.value:,} {kind}s using it.")
            root.children += [TreeNode(id=i.id, type=kind, relation=f"used by {kind}s",
                                       downloads_30d=i.downloads_30d, likes=i.likes)
                              for i in linked.top[:tree.top]]
    elif repo.space:
        for kind, ids in (("model", repo.space.models), ("dataset", repo.space.datasets)):
            if ids:
                root.child_counts[f"uses {kind}s"] = len(ids)
                root.children += [TreeNode(id=i, type=kind, relation=f"uses {kind}s")
                                  for i in ids[:tree.top]]
        tree.notes.append("The Hub lists what a Space uses in no particular order.")
