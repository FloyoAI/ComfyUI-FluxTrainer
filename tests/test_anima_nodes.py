"""Exercise the actual node registrations with a minimal ComfyUI host interface."""

import importlib.util
import json
from pathlib import Path
import stat
import sys
import types
import unittest
from unittest.mock import patch, Mock

from test_anima import Fixture, ROOT


def load_nodes():
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.folder_names_and_paths = {key: None for key in ("diffusion_models", "unet", "text_encoders", "clip", "vae")}
    folder_paths.get_filename_list = lambda category: [f"{category}.safetensors"]
    name = "fluxtrainer_anima_test"
    package = types.ModuleType(name)
    package.__path__ = [str(ROOT)]
    spec = importlib.util.spec_from_file_location(name + ".nodes_anima", ROOT / "nodes_anima.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {name: package, "folder_paths": folder_paths}):
        spec.loader.exec_module(module)
    return module, folder_paths


NODES, FOLDER_PATHS = load_nodes()


class NodeTests(Fixture):
    def test_registration_includes_legacy_and_anima_nodes(self):
        name = "fluxtrainer_registration_test"
        modules = {}
        for file in ("nodes", "nodes_sd3", "nodes_sdxl"):
            module = types.ModuleType(name + "." + file)
            module.NODE_CLASS_MAPPINGS = {file: object}
            module.NODE_DISPLAY_NAME_MAPPINGS = {file: file}
            modules[module.__name__] = module
        modules["folder_paths"] = FOLDER_PATHS
        spec = importlib.util.spec_from_file_location(name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
        module = importlib.util.module_from_spec(spec)
        modules[name] = module
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(module)
        self.assertEqual(set(module.NODE_CLASS_MAPPINGS), {"nodes", "nodes_sd3", "nodes_sdxl", *NODES.NODE_CLASS_MAPPINGS})
        self.assertEqual(set(module.NODE_CLASS_MAPPINGS), set(module.NODE_DISPLAY_NAME_MAPPINGS))

    def test_all_node_defaults_build_valid_config(self):
        dataset = NODES.AnimaDatasetConfig().create_config(str(self.images), 1024, 1, 1, ".txt", "test character")[0]
        settings = {}
        for section in ("required", "optional"):
            for key, value in NODES.InitAnimaTraining.INPUT_TYPES()[section].items():
                if len(value) > 1 and "default" in value[1]:
                    settings[key] = value[1]["default"]
        result = NODES.InitAnimaTraining().configure(self.models, dataset, **settings)[0]
        self.assertEqual(result["training_type"], "lora")
        self.assertEqual(result["args"]["network_dim"], 16)

    def test_model_picker_uses_legacy_folder_aliases(self):
        with patch.object(FOLDER_PATHS, "folder_names_and_paths", {"unet": None, "clip": None, "vae": None}), \
             patch.object(FOLDER_PATHS, "get_full_path", create=True, side_effect=lambda category, name: self.models[name]):
            selected = NODES.AnimaModelSelect().select("transformer", "qwen3", "vae")[0]
        self.assertEqual(selected, self.models)

    def test_output_dir_strips_floyo_outputs_prefix(self):
        base = self.root / "comfy-output"
        cases = {
            "#outputs/Anima": base / "Anima",
            "output/Anima": base / "Anima",
            "(as-input)#outputs/Anima": base / "Anima",
            "#outputs": base,
            "output": base,
            "#outputs/anima": base / "anima",
            "anima": base / "anima",
            "/abs/Anima": Path("/abs/Anima"),
        }
        with patch.object(FOLDER_PATHS, "get_output_directory", create=True, return_value=str(base)):
            for raw, expected in cases.items():
                with self.subTest(raw=raw):
                    self.assertEqual(NODES.resolve_output_root(raw), expected)

    def test_training_reports_checkpoints_under_outputs(self):
        run_dir = self.root / "Anima" / "anima_lora-run"
        run_dir.mkdir(parents=True)
        (run_dir / "anima_lora.safetensors").write_bytes(b"lora")
        (run_dir / "anima_lora-step00001500.safetensors").write_bytes(b"step")
        result = {"model_path": str(run_dir / "anima_lora.safetensors"), "action": "train"}
        mm = types.ModuleType("comfy.model_management")
        mm.unload_all_models = Mock()
        mm.soft_empty_cache = Mock()
        mm.throw_exception_if_processing_interrupted = Mock()
        utils = types.ModuleType("comfy.utils")
        utils.ProgressBar = Mock()
        comfy = types.ModuleType("comfy")
        comfy.model_management, comfy.utils = mm, utils
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": mm, "comfy.utils": utils}), \
             patch.object(FOLDER_PATHS, "get_output_directory", create=True, return_value=str(self.root)), \
             patch.object(NODES, "execute", return_value=(result, run_dir)) as execute:
            output = NODES.AnimaTrain().run(self.config(), action="train", output_dir="#outputs/Anima", unique_id="test-node-5")
        self.assertEqual(execute.call_args.args[1], self.root / "Anima")
        self.assertEqual(output["ui"]["files"], [
            {"filename": "anima_lora-step00001500.safetensors", "subfolder": "Anima/anima_lora-run", "type": "output"},
            {"filename": "anima_lora.safetensors", "subfolder": "Anima/anima_lora-run", "type": "output"},
        ])

    def run_train(self, comfy_root, config, *, floyo, prepare=None, **kwargs):
        """Run AnimaTrain(action=train) against a fake ComfyUI at ``comfy_root``.

        ``prepare(run_dir)`` runs after the fake backend has written its checkpoints.
        """
        output_dir = comfy_root / "output"
        run_dir = output_dir / "Anima" / "anima_lora-run"
        run_dir.mkdir(parents=True)
        (run_dir / "anima_lora.safetensors").write_bytes(b"final lora")
        (run_dir / "anima_lora-step00000250.safetensors").write_bytes(b"step")
        if prepare:
            prepare(run_dir)
        team = comfy_root / "#models" / "loras"
        loras = [str(comfy_root / "models" / "loras")]
        if floyo:
            team.mkdir(parents=True)
            loras.append(str(team) + "/")  # extra_model_paths.yaml spells it "#models/loras/"
        result = {"model_path": str(run_dir / "anima_lora.safetensors"), "action": "train"}
        mm = types.ModuleType("comfy.model_management")
        mm.unload_all_models = Mock()
        mm.soft_empty_cache = Mock()
        mm.throw_exception_if_processing_interrupted = Mock()
        utils = types.ModuleType("comfy.utils")
        utils.ProgressBar = Mock()
        comfy = types.ModuleType("comfy")
        comfy.model_management, comfy.utils = mm, utils
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": mm, "comfy.utils": utils}), \
             patch.object(FOLDER_PATHS, "get_output_directory", create=True, return_value=str(output_dir)), \
             patch.object(FOLDER_PATHS, "base_path", str(comfy_root), create=True), \
             patch.object(FOLDER_PATHS, "models_dir", str(comfy_root / "models"), create=True), \
             patch.object(FOLDER_PATHS, "get_folder_paths", create=True, side_effect=lambda name: list(loras)), \
             patch.object(NODES, "execute", return_value=(result, run_dir)) as execute:
            self.execute = execute
            output = NODES.AnimaTrain().run(config, action="train", output_dir="#outputs/Anima",
                                            unique_id="test-node-6", **kwargs)
        return output, run_dir, execute

    def test_floyo_lora_copy_goes_to_team_loras(self):
        comfy_root = self.root / "comfy"
        output, run_dir, _ = self.run_train(comfy_root, self.config(), floyo=True, copy_to_model_folder=True)
        copied = comfy_root / "#models" / "loras" / "anima" / "anima_lora-run" / "anima_lora.safetensors"
        self.assertEqual(copied.read_bytes(), b"final lora")
        self.assertEqual(output["result"][0], str(copied))
        self.assertFalse((comfy_root / "models").exists(), "nothing may go to the shared model store")
        self.assertEqual(sorted(p.name for p in run_dir.iterdir()),
                         ["anima_lora-step00000250.safetensors", "anima_lora.safetensors"])
        self.assertEqual([f["filename"] for f in output["ui"]["files"]],
                         ["anima_lora-step00000250.safetensors", "anima_lora.safetensors"])

    def test_floyo_full_finetune_copy_fails_before_training(self):
        with self.assertRaisesRegex(ValueError, "only for LoRA"):
            self.run_train(self.root / "comfy", self.config(training_type="full"), floyo=True,
                           copy_to_model_folder=True)
        self.execute.assert_not_called()
        self.assertFalse((self.root / "comfy" / "models").exists())

    def test_floyo_full_finetune_without_copy_still_runs(self):
        output, _, execute = self.run_train(self.root / "comfy", self.config(training_type="full"), floyo=True)
        execute.assert_called_once()
        self.assertEqual(len(output["ui"]["files"]), 2)

    def test_unwritable_team_folder_fails_before_training(self):
        # The folder exists but ComfyUI's user cannot write into it (seen with a dispatcher on umask 022).
        with patch.object(NODES.os, "access", return_value=False), \
             self.assertRaisesRegex(ValueError, "cannot write to the team's LoRA folder"):
            self.run_train(self.root / "comfy", self.config(), floyo=True, copy_to_model_folder=True)
        self.execute.assert_not_called()

    def test_copy_error_after_training_keeps_outputs(self):
        comfy_root = self.root / "comfy"
        with patch.object(NODES, "copy_whole", side_effect=PermissionError(13, "Permission denied")):
            output, run_dir, _ = self.run_train(comfy_root, self.config(), floyo=True, copy_to_model_folder=True)
        self.assertEqual(output["result"][0], str(run_dir / "anima_lora.safetensors"))
        self.assertIn("Permission denied", json.loads(output["ui"]["text"][0])["model_folder_error"])
        self.assertEqual(len(output["ui"]["files"]), 2)

    @staticmethod
    def owner_only(run_dir):
        """What safetensors 0.8 does: every checkpoint is saved 0600 whatever the umask."""
        for checkpoint in run_dir.glob("*.safetensors"):
            checkpoint.chmod(0o600)

    @staticmethod
    def mode(path):
        return stat.S_IMODE(path.lstat().st_mode)

    def test_checkpoints_get_the_umask_permissions(self):
        # On Floyo, ComfyUI writes as comfy (umask 002) and the dispatcher reads through group comfy.
        for umask, expected in ((0o002, 0o664), (0o022, 0o644)):
            with self.subTest(umask=oct(umask)), patch.object(NODES, "process_umask", return_value=umask):
                output, run_dir, _ = self.run_train(self.root / f"comfy-{umask:o}", self.config(), floyo=True,
                                                    prepare=self.owner_only)
                self.assertEqual({p.name: self.mode(p) for p in run_dir.iterdir()},
                                 {"anima_lora.safetensors": expected, "anima_lora-step00000250.safetensors": expected})
                self.assertEqual(len(output["ui"]["files"]), 2)

    def test_floyo_copy_is_readable_by_the_dispatcher(self):
        comfy_root = self.root / "comfy"
        with patch.object(NODES, "process_umask", return_value=0o002):
            self.run_train(comfy_root, self.config(), floyo=True, copy_to_model_folder=True, prepare=self.owner_only)
        copied = comfy_root / "#models" / "loras" / "anima" / "anima_lora-run" / "anima_lora.safetensors"
        self.assertEqual(self.mode(copied), 0o664)

    def test_permissions_reach_nested_files_and_never_follow_links(self):
        outside = self.root / "outside.safetensors"
        outside.write_bytes(b"not ours")
        outside.chmod(0o600)

        def prepare(run_dir):
            self.owner_only(run_dir)
            (run_dir / "sample").mkdir()
            (run_dir / "sample" / "image.png").write_bytes(b"png")
            (run_dir / "sample" / "image.png").chmod(0o600)
            (run_dir / "link.bin").symlink_to(outside)
            (run_dir / "kept.txt").write_text("already readable")
            (run_dir / "kept.txt").chmod(0o640)

        with patch.object(NODES, "process_umask", return_value=0o077):
            _, run_dir, _ = self.run_train(self.root / "strict", self.config(), floyo=False, prepare=prepare)
        self.assertEqual(self.mode(outside), 0o600)
        self.assertEqual(self.mode(run_dir / "kept.txt"), 0o640, "bits are only ever added")
        with patch.object(NODES, "process_umask", return_value=0o002):
            _, run_dir, _ = self.run_train(self.root / "shared", self.config(), floyo=False, prepare=prepare)
        self.assertEqual(self.mode(run_dir / "sample" / "image.png"), 0o664)
        self.assertEqual(self.mode(outside), 0o600, "a link in the run folder is never followed")

    def test_process_umask_reads_the_kernel_value(self):
        if not Path("/proc/self/status").exists():
            self.skipTest("needs /proc")
        previous = NODES.os.umask(0o027)
        try:
            self.assertEqual(NODES.process_umask(), 0o027)
        finally:
            NODES.os.umask(previous)

    def test_copy_outside_floyo_keeps_models_folder(self):
        comfy_root = self.root / "comfy"
        output, _, _ = self.run_train(comfy_root, self.config(), floyo=False, copy_to_model_folder=True)
        copied = comfy_root / "models" / "loras" / "anima" / "anima_lora-run" / "anima_lora.safetensors"
        self.assertEqual(copied.read_bytes(), b"final lora")
        self.assertEqual(output["result"][0], str(copied))

    def test_validate_node_returns_ui_report_and_does_not_unload_models(self):
        mm = types.ModuleType("comfy.model_management")
        mm.unload_all_models = Mock(side_effect=AssertionError("validation must not unload models"))
        mm.soft_empty_cache = Mock()
        mm.throw_exception_if_processing_interrupted = Mock()
        utils = types.ModuleType("comfy.utils")
        utils.ProgressBar = Mock()
        comfy = types.ModuleType("comfy")
        comfy.model_management, comfy.utils = mm, utils
        result = {"model_path": "", "action": "validate"}
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": mm, "comfy.utils": utils}), \
             patch.object(FOLDER_PATHS, "get_output_directory", create=True, return_value=str(self.root)), \
             patch.object(NODES, "execute", return_value=(result, self.root / "run")) as execute:
            output = NODES.AnimaTrain().run(self.config(), unique_id="test-node-4")
        self.assertEqual(output["result"][0], "")
        self.assertEqual(json.loads(output["ui"]["text"][0])["action"], "validate")
        self.assertEqual(execute.call_args.kwargs["action"], "validate")
        utils.ProgressBar.assert_called_once_with(1500, node_id="test-node-4")
        mm.unload_all_models.assert_not_called()

    def test_examples_only_contain_registered_nodes_and_default_to_validate(self):
        for path in (ROOT / "example_workflows").glob("anima*_api.json"):
            with self.subTest(path=path.name):
                graph = json.loads(path.read_text())
                for node in graph.values():
                    cls = NODES.NODE_CLASS_MAPPINGS[node["class_type"]]
                    required = cls.INPUT_TYPES()["required"]
                    self.assertTrue(set(required) <= node["inputs"].keys())
                    if node["class_type"] == "AnimaTrain":
                        self.assertEqual(node["inputs"]["action"], "validate")
                    for key, value in node["inputs"].items():
                        if isinstance(value, list):
                            source = graph[value[0]]
                            output = NODES.NODE_CLASS_MAPPINGS[source["class_type"]].RETURN_TYPES[value[1]]
                            self.assertEqual(required[key][0], output)

    def test_ui_examples_preserve_widgets_and_bidirectional_links(self):
        paths = list((ROOT / "example_workflows").glob("anima_*.json"))
        self.assertEqual(len(paths), 4)
        for path in paths:
            if path.name.endswith("_api.json"):
                continue
            graph = json.loads(path.read_text())
            api = json.loads(path.with_name(path.stem + "_api.json").read_text())
            by_id = {node["id"]: node for node in graph["nodes"]}
            for link_id, source_id, source_slot, target_id, target_slot, socket_type in graph["links"]:
                self.assertIn(link_id, by_id[source_id]["outputs"][source_slot]["links"])
                self.assertEqual(by_id[target_id]["inputs"][target_slot]["link"], link_id)
                self.assertEqual(by_id[source_id]["outputs"][source_slot]["type"], socket_type)
            for node in graph["nodes"]:
                schema = NODES.NODE_CLASS_MAPPINGS[node["type"]].INPUT_TYPES()
                expected = []
                for section in ("required", "optional"):
                    for key in schema.get(section, {}):
                        value = api[str(node["id"])]["inputs"].get(key)
                        if value is not None and not isinstance(value, list):
                            expected.append(value)
                            if key == "seed":
                                expected.append("fixed")
                self.assertEqual(node["widgets_values"], expected)


if __name__ == "__main__":
    unittest.main()
