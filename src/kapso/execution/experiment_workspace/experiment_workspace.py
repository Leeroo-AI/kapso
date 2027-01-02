# Experiment Workspace - Manages Experiment Sessions with Pluggable Coding Agents
#
# This class manages:
# - Git workspace for experiments
# - Branch management per experiment
# - Session creation with pluggable coding agents
# - Cost tracking across sessions

import os
import uuid
import shutil
import threading
import tempfile
from contextlib import contextmanager
from typing import Iterator, List, Optional

import git

from kapso.execution.coding_agents.base import CodingAgentConfig
from kapso.execution.coding_agents.factory import CodingAgentFactory
from kapso.execution.experiment_workspace.experiment_session import ExperimentSession
from kapso.execution.memories.repo_memory import RepoMemoryManager
from kapso.execution.memories.repo_memory.builders import UPDATE_PAYLOAD_MAX_CHARS


class WorkspaceCheckoutError(RuntimeError):
    """Raised when a branch checkout would require destructive cleanup."""

    def __init__(
        self,
        workspace_dir: str,
        branch_name: str,
        status_lines: List[str],
        git_error: str,
    ):
        self.workspace_dir = workspace_dir
        self.branch_name = branch_name
        self.status_lines = status_lines
        self.git_error = git_error

        status = "\n".join(f"  {line}" for line in status_lines)
        if not status:
            status = "  (working tree status unavailable or clean)"
        super().__init__(
            f"Could not checkout branch '{branch_name}' in {workspace_dir} without "
            f"modifying local files. Resolve or move the listed changes and retry.\n"
            f"Working tree status:\n{status}\nGit error: {git_error}"
        )


class ExperimentWorkspace:
    """
    Manages experiment sessions with pluggable coding agents.
    
    Creates isolated git workspaces for experimentation. Each experiment
    runs in its own branch, allowing tree-based exploration of solutions.
    
    Supports multiple coding agents (Claude Code, Codex, Gemini, OpenHands)
    through the CodingAgentConfig system.
    """
    

    def __init__(
        self,
        coding_agent_config: CodingAgentConfig,
        workspace_dir: str,
        initial_repo: Optional[str] = None,
        repo_memory_failure_policy: str = RepoMemoryManager.DEFAULT_FAILURE_POLICY,
        repo_memory_max_retries: int = RepoMemoryManager.DEFAULT_MAX_RETRIES,
        repo_memory_update_payload_max_chars: int = UPDATE_PAYLOAD_MAX_CHARS,
        llm_backend=None,
    ):
        """
        Initialize the Experiment Workspace.
        
        Args:
            coding_agent_config: Configuration for the coding agent (required)
            workspace_dir: Path to the workspace directory (required)
            initial_repo: Optional local filesystem path to a repository to COPY/CLONE
                into this workspace. This enables "improve an existing repo" workflows.
            repo_memory_failure_policy: ``warn`` or ``fail`` for optional
                RepoMemory enrichment failures
            repo_memory_max_retries: Structured-response repair attempts after
                the first RepoMemory response
            repo_memory_update_payload_max_chars: Changed-file text one
                RepoMemory update call carries before it is windowed
            llm_backend: Shared configured backend for utility completions
        """
        
        # Absolute: session clones commit their run data by this path from
        # their own working directory, and a relative one is "outside
        # repository" there.
        self.workspace_dir = os.path.abspath(workspace_dir)
        os.makedirs(self.workspace_dir, exist_ok=True)
        self.initial_repo = os.path.abspath(initial_repo) if initial_repo else None
        self.is_seeded = self.initial_repo is not None
        self.repo_memory_failure_policy = (
            RepoMemoryManager.normalize_failure_policy(
                repo_memory_failure_policy
            )
        )
        self.repo_memory_max_retries = (
            RepoMemoryManager.normalize_max_retries(
                repo_memory_max_retries
            )
        )
        self.repo_memory_update_payload_max_chars = (
            RepoMemoryManager.normalize_update_payload_max_chars(
                repo_memory_update_payload_max_chars
            )
        )
        self.llm_backend = llm_backend
        
        # Initialize git repository.
        #
        # Two modes:
        # - Empty workspace (default): start from a fresh git repo (used by many benchmarks).
        # - Seeded workspace: start from an existing local repo (copy/clone) so experiments
        #   mutate an input codebase rather than creating everything from scratch.
        if self.is_seeded:
            self.repo = self._init_from_seed_repo(self.initial_repo)
        else:
            self.repo = git.Repo.init(self.workspace_dir)

        # Repo-local git config that helps push branches back into this workspace repo.
        # This is intentionally local-only (not committed).
        with self.repo.config_writer() as git_config:
            git_config.set_value("user", "name", "Experiment Workspace")
            git_config.set_value("user", "email", "workspace@experiment.com")
            # Needed because we may push to non-bare repos (this workspace is a working repo).
            git_config.set_value("receive", "denyCurrentBranch", "ignore")
        
        # Store coding agent config
        self.coding_agent_config = coding_agent_config
        
        # Cost tracking
        self.previous_sessions_cost = 0
        self.repo_lock = threading.Lock()
        
        # Ensure we have a stable baseline branch called "main".
        # Many parts of the execution engine assume "main" exists and is the default parent.
        self._ensure_main_branch()

        # Ensure `sessions/` is ignored in the workspace repo.
        # Sessions contain nested git clones and should never appear as "untracked noise"
        # in the workspace repo status.
        self._ensure_workspace_gitignore()

    def get_current_branch(self) -> str:
        """Get the current active branch name."""
        return self.repo.active_branch.name
    
    def switch_branch(self, branch_name: str) -> None:
        """
        Switch to an existing branch.

        Untracked files that ``branch_name`` itself tracks are removed
        first: a checkout's contract is to materialize the branch, so those
        paths end up branch-owned either way — and their local shadows
        (typically interpreter junk like ``__pycache__`` committed into an
        experiment branch by a session) would otherwise abort the final
        checkout, losing the campaign artifact. Every other local file
        keeps git's safety boundary: genuinely novel untracked files are
        never touched, and modified tracked files still fail the checkout
        with a detailed error instead of Kapso running ``git clean`` behind
        the caller's back.

        Args:
            branch_name: Name of branch to switch to
        """
        # -z: without it git C-quotes a non-ASCII name, which then equals
        # no path on disk.
        target_tracked = set(
            self.repo.git.ls_tree(
                "-r", "-z", "--name-only", branch_name
            ).split("\0")
        )
        for relative_path in sorted(
            target_tracked.intersection(self.repo.untracked_files)
        ):
            os.remove(os.path.join(self.workspace_dir, relative_path))
        try:
            self.repo.git.checkout(branch_name)
        except git.GitCommandError as exc:
            try:
                status_lines = self.repo.git.status(
                    "--short", "--untracked-files=all"
                ).splitlines()
            except git.GitCommandError:
                status_lines = []
            raise WorkspaceCheckoutError(
                workspace_dir=self.workspace_dir,
                branch_name=branch_name,
                status_lines=status_lines,
                git_error=str(exc),
            ) from exc

    @contextmanager
    def materialize_ref(self, ref: str) -> Iterator[str]:
        """Yield a temporary detached worktree containing exactly ``ref``.

        Evaluators and read-only agents can inspect a candidate without changing
        the root workspace's active branch. The worktree is removed on exit,
        including when the caller raises.
        """
        try:
            self.repo.commit(ref)
        except (git.BadName, ValueError) as exc:
            raise ValueError(f"Unknown Git ref: {ref}") from exc

        worktree_dir = tempfile.mkdtemp(prefix="kapso_candidate_")
        os.rmdir(worktree_dir)
        try:
            self.repo.git.worktree("add", "--detach", worktree_dir, ref)
            yield worktree_dir
        finally:
            try:
                self.repo.git.worktree("remove", "--force", worktree_dir)
            except git.GitCommandError:
                shutil.rmtree(worktree_dir, ignore_errors=True)
                try:
                    self.repo.git.worktree("prune")
                except git.GitCommandError:
                    pass
    
    def create_branch(self, branch_name: str) -> None:
        """
        Create and switch to a new branch.
        
        Args:
            branch_name: Name for the new branch
        """
        self.repo.git.checkout('-b', branch_name)

    # =========================================================================
    # Seeding / bootstrap helpers
    # =========================================================================

    def _init_from_seed_repo(self, initial_repo: str) -> git.Repo:
        """
        Initialize this workspace from an existing local repository path.
        
        IMPORTANT DESIGN NOTE:
        - We do NOT mutate the seed repo in-place.
        - We clone/copy it into this workspace directory so we can diff "evolved"
          branches against the baseline without touching the original.
        """
        if not os.path.exists(initial_repo):
            raise FileNotFoundError(f"Initial repo path does not exist: {initial_repo}")

        # If seed is a git repo, do a proper git clone to preserve history.
        # Otherwise, copy the directory and initialize a new git repo.
        try:
            _ = git.Repo(initial_repo)
            is_git_repo = True
        except Exception:
            is_git_repo = False

        # Workspace dir must be empty before we populate it.
        if os.path.exists(self.workspace_dir) and os.listdir(self.workspace_dir):
            raise ValueError(
                f"Workspace directory must be empty to seed it: {self.workspace_dir}"
            )

        if is_git_repo:
            repo = git.Repo.clone_from(initial_repo, self.workspace_dir)
        else:
            shutil.copytree(
                initial_repo,
                self.workspace_dir,
                dirs_exist_ok=True,
                ignore=self._seed_copy_ignore,
            )
            repo = git.Repo.init(self.workspace_dir)
            repo.git.add(".")
            repo.git.commit("-m", "chore(kapso): seed workspace from directory")

        return repo

    def _seed_copy_ignore(self, directory: str, names: List[str]) -> set:
        """What the seed copy skips.

        Bytecode must not enter the seed commit: the add-all runs before the
        workspace .gitignore exists, and tracked .pyc goes stale on re-import
        and blocks every later branch checkout.

        The workspace itself must not enter either. ``--output ./campaign``
        inside the seeded repo is the natural thing to type; the constructor
        creates that directory before copytree lists the seed, so without this
        the half-filled workspace is copied into itself and committed as part
        of the baseline.
        """
        skipped = set(shutil.ignore_patterns("__pycache__", "*.pyc")(directory, names))
        parent = os.path.realpath(directory)
        workspace = os.path.realpath(self.workspace_dir)
        skipped.update(
            name for name in names if os.path.join(parent, name) == workspace
        )
        return skipped

    def _ensure_main_branch(self) -> None:
        """
        Ensure the workspace has a branch named "main" checked out.
        
        This keeps downstream logic simple because ExperimentSession defaults to
        parent_branch_name="main".
        """
        existing = {branch.name for branch in self.repo.branches}
        if "main" in existing:
            try:
                current = self.repo.active_branch.name
            except (TypeError, git.GitCommandError):
                current = None
            if current != "main":
                self.switch_branch("main")
            return

        try:
            current = self.repo.active_branch.name
        except (TypeError, git.GitCommandError):
            # Detached HEAD or unusual repo state with no main ref: create main
            # at the current commit without altering any existing branch.
            self.repo.git.checkout("-b", "main")
            return

        if current != "main":
            # Only a fresh repository with no existing main reaches this path.
            self.repo.git.branch("-M", "main")

    def _ensure_workspace_gitignore(self) -> None:
        """
        Ensure `.gitignore` includes patterns needed by the experimentation engine.
        
        We append patterns instead of overwriting existing .gitignore, because
        seeded repos often have important ignore rules already.
        """
        gitignore_path = os.path.join(self.workspace_dir, ".gitignore")
        # Keep session clones out of the workspace repo.
        # Keep generic logs ignored, BUT explicitly allow `changes.log` so it is committed
        # into experiment branches as an audit trail (RepoMemory observability).
        #
        # IMPORTANT: Ordering matters in .gitignore.
        # The negation rule (`!changes.log`) must appear after `*.log`.
        required_lines = [
            "sessions/*",
            "*.log",
            "!changes.log",
            ".kapso/run_state.json",
            ".kapso/.run_state.*.tmp",
            # The status file (observability) exists from workspace setup
            # on; campaign state like the checkpoint, never branch content.
            ".kapso/status.json",
            ".kapso/.status.*.tmp",
            # The inbox record and the launch record (design v4) are
            # campaign state like the checkpoint, never branch content;
            # so are the notes the person leaves (`kapso inbox note`).
            ".kapso/inbox.jsonl",
            ".kapso/launch.json",
            ".kapso/notes.jsonl",
            # An open change request's mark and the history's rewrite are
            # campaign state like the checkpoint, never branch content.
            ".kapso/evaluation_change_open.*",
            ".kapso/.experiment_history.*.tmp",
            # The solution record build() writes when it returns.
            ".kapso/solution.json",
            # Campaign shared cache holds large reusable artifacts (tables,
            # embeddings); they must never enter experiment branches.
            ".kapso/shared_cache/",
            # The per-session MCP config the Claude Code adapter writes into
            # the workspace carries gate credentials (API keys, the hosted
            # Leeroopedia token); sessions used to commit it into experiment
            # branches.
            ".claude_mcp/",
            # A harness's staged files (kapso.harness.staging): the skills,
            # hooks and delegates each host discovers in its own directory,
            # the task statement copied into every session, and the link to
            # the campaign's prepared resources (no trailing slash: a symlink
            # and a file must match too). Never branch content.
            ".claude/",
            ".agents/",
            ".codex/",
            "kapso_task.md",
            "prepared",
            # Seeded repos may arrive with bytecode; once tracked it goes
            # stale on re-import and blocks every later branch checkout.
            "__pycache__/",
            "*.pyc",
        ]

        existing = ""
        if os.path.exists(gitignore_path):
            with open(gitignore_path, "r") as f:
                existing = f.read()

        # Whole lines: a seed whose ignore file mentions `.claude/` in a
        # comment or ignores `data/prepared/` has not ignored these.
        present = {line.strip() for line in existing.splitlines()}
        to_add = [line for line in required_lines if line not in present]
        if not to_add:
            return

        # Append with a clear marker so humans know this is infrastructure.
        with open(gitignore_path, "a") as f:
            if existing and not existing.endswith("\n"):
                f.write("\n")
            f.write("\n# Kapso experimentation engine\n")
            for line in to_add:
                f.write(line + "\n")

        # Commit the ignore change so all experiment branches inherit it.
        self.repo.git.add([".gitignore"])
        try:
            self.repo.git.commit("-m", "chore(kapso): ignore experiment sessions")
        except git.GitCommandError:
            # Nothing to commit (rare). Keep silent.
            pass
    
    def create_experiment_session(
        self, 
        branch_name: str, 
        parent_branch_name: str = "main",
        llm=None,
        continue_branch: bool = False,
    ) -> ExperimentSession:
        """
        Create a new experiment session.
        
        Each session:
        - Clones the repo to an isolated folder
        - Checks out from parent branch (inherits parent's code)
        - Creates a new experiment branch
        - Uses the configured coding agent
        
        Args:
            branch_name: Name for the experiment branch
            parent_branch_name: Branch to inherit code from
            llm: Optional LLM used for RepoMemory enrichment
            continue_branch: The inbox continuation — take the branch as it
                is instead of recreating it from the parent
            
        Returns:
            ExperimentSession ready for code generation
        """
        print(f"Creating experiment session for branch {branch_name} with parent {parent_branch_name}")
        
        session_folder = os.path.join(self.workspace_dir, 'sessions', branch_name)
        
        # Create session with coding agent config
        session = ExperimentSession(
            main_repo=self.repo,
            session_folder=session_folder,
            coding_agent_config=self.coding_agent_config,
            parent_branch_name=parent_branch_name,
            branch_name=branch_name,
            repo_memory_llm=(
                llm if llm is not None else self.llm_backend
            ),
            repo_memory_failure_policy=self.repo_memory_failure_policy,
            repo_memory_max_retries=self.repo_memory_max_retries,
            repo_memory_update_payload_max_chars=(
                self.repo_memory_update_payload_max_chars
            ),
            llm_backend=self.llm_backend,
            continue_branch=continue_branch,
        )
        
        return session
    
    def finalize_session(self, session: ExperimentSession) -> None:
        """
        Finalize an experiment session.
        
        Collects cost and closes the session (commits, pushes, cleanup).
        
        Args:
            session: The session to finalize
        """
        cost = session.get_cumulative_cost()
        with self.repo_lock:
            self.previous_sessions_cost += cost
            session.close_session()
    
    def cleanup(self) -> None:
        """
        Clean up the entire workspace.
        
        Removes the workspace folder and all its contents.
        """
        shutil.rmtree(self.workspace_dir, ignore_errors=True)

    def get_cumulative_cost(self) -> float:
        """
        Get total cost across all sessions.
        
        Returns:
            Total cost in dollars
        """
        return self.previous_sessions_cost
