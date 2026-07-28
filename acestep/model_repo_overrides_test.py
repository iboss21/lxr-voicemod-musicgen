"""Tests for deployment-configurable model repo overrides."""

import json
import os
import tempfile
import unittest
from unittest import mock

from acestep import model_repo_overrides
from acestep.model_repo_overrides import get_overrides, reset_cache, resolve_repo_id


class ModelRepoOverridesTest(unittest.TestCase):
    def setUp(self):
        reset_cache()
        self.addCleanup(reset_cache)

    def test_no_env_falls_back_to_default(self):
        """Unset env must leave existing deployments completely unchanged."""

        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_overrides(), {})
            self.assertEqual(
                resolve_repo_id("acestep-v15-turbo", "ACE-Step/Ace-Step1.5"),
                "ACE-Step/Ace-Step1.5",
            )

    def test_inline_json_override_applies(self):
        payload = json.dumps({"acestep-v15-xl-turbo": "myorg/my-turbo"})
        with mock.patch.dict(os.environ, {model_repo_overrides._OVERRIDES_ENV: payload}):
            self.assertEqual(
                resolve_repo_id("acestep-v15-xl-turbo", "ACE-Step/acestep-v15-xl-turbo"),
                "myorg/my-turbo",
            )

    def test_unlisted_model_falls_back_to_default(self):
        """A partial mirror must not break models it doesn't host."""

        payload = json.dumps({"acestep-v15-xl-turbo": "myorg/my-turbo"})
        with mock.patch.dict(os.environ, {model_repo_overrides._OVERRIDES_ENV: payload}):
            self.assertEqual(
                resolve_repo_id("acestep-5Hz-lm-4B", "ACE-Step/acestep-5Hz-lm-4B"),
                "ACE-Step/acestep-5Hz-lm-4B",
            )

    def test_file_path_override_applies(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump({"vae": "myorg/bundle"}, handle)
            path = handle.name
        self.addCleanup(os.unlink, path)

        with mock.patch.dict(os.environ, {model_repo_overrides._OVERRIDES_ENV: path}):
            self.assertEqual(resolve_repo_id("vae", "ACE-Step/Ace-Step1.5"), "myorg/bundle")

    def test_underscore_keys_are_comments(self):
        """Shipped configs document themselves with _comment keys."""

        payload = json.dumps({"_comment": "docs", "vae": "myorg/bundle"})
        with mock.patch.dict(os.environ, {model_repo_overrides._OVERRIDES_ENV: payload}):
            self.assertNotIn("_comment", get_overrides())
            self.assertEqual(len(get_overrides()), 1)

    def test_malformed_json_degrades_to_default(self):
        """A bad override must not take the server down."""

        with mock.patch.dict(os.environ, {model_repo_overrides._OVERRIDES_ENV: "{not json"}):
            self.assertEqual(
                resolve_repo_id("vae", "ACE-Step/Ace-Step1.5"), "ACE-Step/Ace-Step1.5"
            )

    def test_missing_file_degrades_to_default(self):
        with mock.patch.dict(
            os.environ, {model_repo_overrides._OVERRIDES_ENV: "/nonexistent/overrides.json"}
        ):
            self.assertEqual(
                resolve_repo_id("vae", "ACE-Step/Ace-Step1.5"), "ACE-Step/Ace-Step1.5"
            )

    def test_non_object_json_degrades_to_default(self):
        with mock.patch.dict(os.environ, {model_repo_overrides._OVERRIDES_ENV: "[1, 2]"}):
            self.assertEqual(
                resolve_repo_id("vae", "ACE-Step/Ace-Step1.5"), "ACE-Step/Ace-Step1.5"
            )

    def test_shipped_laki_muz_config_is_valid(self):
        """The config committed to this repo must actually parse and map."""

        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(here, "configs", "model_repos", "laki-muz.json")
        with mock.patch.dict(os.environ, {model_repo_overrides._OVERRIDES_ENV: path}):
            overrides = get_overrides()
            self.assertNotIn("_comment", overrides)
            # The four bundle components must all point at the same repo, or
            # the snapshot lands in an inconsistent layout.
            bundle = {
                overrides[name]
                for name in ("acestep-v15-turbo", "acestep-5Hz-lm-1.7B", "vae", "Qwen3-Embedding-0.6B")
            }
            self.assertEqual(len(bundle), 1, f"bundle components disagree: {bundle}")


class UnifiedRepoLayoutTest(unittest.TestCase):
    """Regression tests for the bundle-vs-standalone download layout.

    Previously this was decided by comparing the *repo id* against the
    hardcoded upstream string, so any override'd bundle was mis-laid-out
    (nested one directory too deep, so nothing was found at load time).
    It's now keyed on the model name, which is override-independent.
    """

    def test_bundle_components_are_unified_regardless_of_repo(self):
        from acestep.api.model_download import UNIFIED_REPO_MODELS

        for name in ("acestep-v15-turbo", "acestep-5Hz-lm-1.7B", "vae", "Qwen3-Embedding-0.6B"):
            self.assertIn(name, UNIFIED_REPO_MODELS)

    def test_standalone_models_are_not_unified(self):
        from acestep.api.model_download import UNIFIED_REPO_MODELS

        for name in ("acestep-v15-xl-turbo", "acestep-v15-xl-sft", "acestep-5Hz-lm-4B"):
            self.assertNotIn(name, UNIFIED_REPO_MODELS)


if __name__ == "__main__":
    unittest.main()
