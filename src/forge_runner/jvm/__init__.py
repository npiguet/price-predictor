"""One JVM on Forge and the connector: where they are on disk, its command, its run and its end.

Hides the JARs' names and Forge's version, what the ``java`` on PATH needs, how a
process tree is killed, the handle that ends a JVM with this process, and whose
altered-card scripts are staged. Import it as a module, ``from forge_runner
import jvm``, where a test replaces one of these functions.
"""

from forge_runner.jvm._classpath import (
    build_forge_classpath,
    check_worker_prerequisites,
    forge_dir,
    forge_module_jar,
    project_root,
    resolve_connector_jar,
)
from forge_runner.jvm._custom_cards import (
    STAGED_MANIFEST,
    claim_staging,
    custom_cards_dir,
    unstage_custom_cards,
)
from forge_runner.jvm._job_objects import bind_to_this_process
from forge_runner.jvm._processes import (
    ForgeWorkerTimeout,
    JvmOptions,
    OneShotRun,
    build_jvm_command,
    kill_process_tree,
    run_forge_worker,
)

__all__ = [
    "STAGED_MANIFEST",
    "ForgeWorkerTimeout",
    "JvmOptions",
    "OneShotRun",
    "bind_to_this_process",
    "build_forge_classpath",
    "build_jvm_command",
    "check_worker_prerequisites",
    "claim_staging",
    "custom_cards_dir",
    "forge_dir",
    "forge_module_jar",
    "kill_process_tree",
    "project_root",
    "resolve_connector_jar",
    "run_forge_worker",
    "unstage_custom_cards",
]
