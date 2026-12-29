"""Everything core returns. `None` means unknown; `missing` says why. Zero always means zero."""

from datetime import date, datetime

from pydantic import BaseModel, Field


class Count(BaseModel):
    value: int
    at_least: bool = False  # True when we stopped counting: read it as "1,000+"


class Item(BaseModel):
    id: str
    downloads_30d: int | None = None
    downloads_all_time: int | None = None
    likes: int | None = None


class Linked(BaseModel):
    count: Count
    top: list[Item] = []


class Parameters(BaseModel):
    total: int
    source: str  # "safetensors" or "gguf"; the two can differ for the same model
    by_dtype: dict[str, int] = {}
    architecture: str | None = None
    context_length: int | None = None


class FileInfo(BaseModel):
    path: str
    size: int


class FileGroup(BaseModel):
    extension: str
    files: int
    size: int


class Files(BaseModel):
    count: Count
    current_size: int | None = None  # bytes on the main branch
    by_extension: list[FileGroup] = []
    largest: list[FileInfo] = []
    complete: bool = True  # False: the breakdown covers only the files we listed


class CommitInfo(BaseModel):
    id: str
    title: str
    date: datetime
    authors: list[str] = []


class Commits(BaseModel):
    total: int | None = None
    last_30d: Count
    last_90d: Count
    last_365d: Count
    contributors: Count
    latest: list[CommitInfo] = []


class Discussions(BaseModel):
    open: int
    closed: int
    open_prs: int
    closed_prs: int


class EvalResult(BaseModel):
    dataset: str | None = None
    task: str | None = None
    value: float | str | None = None
    verified: bool = False


class Lineage(BaseModel):
    relation: str | None = None
    base_models: list[str] = []
    children: dict[str, int] = {}


class Viewer(BaseModel):
    """Table facts from the dataset viewer."""

    rows: int | None = None
    rows_estimated: bool = False
    columns: int | None = None  # only when every subset has the same number
    subsets: int = 0
    splits: int = 0
    complete: bool = True


class SpaceInfo(BaseModel):
    sdk: str | None = None
    stage: str | None = None
    hardware: str | None = None
    models: list[str] = []
    datasets: list[str] = []


class Overview(BaseModel):
    id: str
    type: str
    url: str
    fetched_at: datetime
    author: str | None = None
    created_at: datetime | None = None
    last_modified: datetime | None = None
    sha: str | None = None
    private: bool = False
    gated: bool | str = False
    disabled: bool = False
    license: str | None = None
    languages: list[str] = []
    task: str | None = None
    library: str | None = None
    tags: list[str] = []
    papers: list[str] = []
    trained_on: list[str] = []
    downloads_30d: int | None = None
    downloads_all_time: int | None = None
    likes: int | None = None
    trending_score: float | None = None
    storage_used: int | None = None  # bytes, history included, as the Hub reports it
    parameters: Parameters | None = None
    lineage: Lineage | None = None
    evaluations: list[EvalResult] = []
    files: Files | None = None
    commits: Commits | None = None
    discussions: Discussions | None = None
    linked_spaces: Linked | None = None
    linked_models: Linked | None = None
    viewer: Viewer | None = None
    space: SpaceInfo | None = None
    files_with_security_issues: int | None = None
    same_id_as: list[str] = Field([], description="Other repo types that share this id")
    missing: dict[str, str] = {}


class HistoryPoint(BaseModel):
    day: date
    downloads_30d: int | None = None
    downloads_all_time: int | None = None
    likes: int | None = None
    downloads: int | None = None  # since the previous point
    span_days: int | None = None  # days since the previous point
    downloads_per_day: float | None = None
    estimated: bool = False  # True: an average over a gap, not a measured day


class History(BaseModel):
    id: str
    type: str
    source: str
    source_url: str
    points: list[HistoryPoint]
    downloads_gained: int | None = None
    likes_gained: int | None = None
    notes: list[str] = []


class TreeNode(BaseModel):
    id: str
    type: str = "model"
    relation: str | None = None
    downloads_30d: int | None = None
    likes: int | None = None
    child_counts: dict[str, int] = {}
    children: list["TreeNode"] = []


class Tree(BaseModel):
    root: TreeNode
    parents: list[TreeNode] = []  # each parent's own parents are its `children`
    top: int
    depth: int
    notes: list[str] = []


class Comparison(BaseModel):
    repos: list[Overview]


class Profile(BaseModel):
    name: str
    kind: str  # "user" or "org"
    full_name: str | None = None
    url: str
    followers: int | None = None
    includes_private: bool = False
    orgs: list[str] = []
    models: Linked
    datasets: Linked
    spaces: Linked
    downloads_30d: int
    downloads_all_time: int
    likes: int
    notes: list[str] = []


class Badge(BaseModel):
    label: str
    value: str
    as_of: date
    svg: str
