"""
NOPREPP — Key Manager Tests

Tests: vault creation, key storage/retrieval/deletion, encryption,
error handling. Uses temporary directory for vault files.
"""

import os
import sys
import tempfile
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.backend.modules.key_manager import (
    KeyVault,
    KeyVaultError,
    generate_master_key,
    HAS_CRYPTO,
)


# Skip all encryption tests if cryptography is not installed
needs_crypto = pytest.mark.skipif(
    not HAS_CRYPTO,
    reason="cryptography library not installed"
)


class TestKeyVaultBasic:
    """Test vault creation and file management."""

    def test_vault_creates_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            vault_dir = os.path.join(tmpdir, "vault")
            vault = KeyVault(vault_dir=vault_dir)
            assert os.path.exists(vault_dir)

    def test_vault_no_master_key_raises(self):
        """Operations fail without master key."""
        old = os.environ.pop("NOPREPP_MASTER_KEY", None)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                vault = KeyVault(vault_dir=tmpdir)
                if HAS_CRYPTO:
                    with pytest.raises(KeyVaultError, match="Master encryption key"):
                        vault.store_key("user1", "anthropic", "sk-test")
        finally:
            if old:
                os.environ["NOPREPP_MASTER_KEY"] = old


@needs_crypto
class TestKeyVaultEncryption:
    """Test encrypted key storage and retrieval."""

    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.master_key = generate_master_key()
        self.vault = KeyVault(vault_dir=self.tmpdir, master_key=self.master_key)

    def teardown_method(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_store_and_retrieve(self):
        self.vault.store_key("user1", "anthropic", "sk-ant-test-key")
        key = self.vault.get_key("user1", "anthropic")
        assert key == "sk-ant-test-key"

    def test_retrieve_nonexistent(self):
        key = self.vault.get_key("user1", "anthropic")
        assert key is None

    def test_multiple_providers(self):
        self.vault.store_key("user1", "anthropic", "sk-ant-123")
        self.vault.store_key("user1", "openai", "sk-openai-456")
        self.vault.store_key("user1", "google", "aiza-789")
        assert self.vault.get_key("user1", "anthropic") == "sk-ant-123"
        assert self.vault.get_key("user1", "openai") == "sk-openai-456"
        assert self.vault.get_key("user1", "google") == "aiza-789"

    def test_multiple_users(self):
        self.vault.store_key("user1", "anthropic", "key-1")
        self.vault.store_key("user2", "anthropic", "key-2")
        assert self.vault.get_key("user1", "anthropic") == "key-1"
        assert self.vault.get_key("user2", "anthropic") == "key-2"

    def test_overwrite_key(self):
        self.vault.store_key("user1", "anthropic", "old-key")
        self.vault.store_key("user1", "anthropic", "new-key")
        assert self.vault.get_key("user1", "anthropic") == "new-key"

    def test_delete_key(self):
        self.vault.store_key("user1", "anthropic", "sk-test")
        assert self.vault.delete_key("user1", "anthropic") is True
        assert self.vault.get_key("user1", "anthropic") is None

    def test_delete_nonexistent(self):
        assert self.vault.delete_key("user1", "anthropic") is False

    def test_list_providers(self):
        self.vault.store_key("user1", "anthropic", "key1")
        self.vault.store_key("user1", "openai", "key2")
        providers = self.vault.list_providers("user1")
        assert set(providers) == {"anthropic", "openai"}

    def test_list_providers_empty(self):
        providers = self.vault.list_providers("user1")
        assert providers == []

    def test_has_key(self):
        self.vault.store_key("user1", "anthropic", "test")
        assert self.vault.has_key("user1", "anthropic") is True
        assert self.vault.has_key("user1", "openai") is False

    def test_delete_vault(self):
        self.vault.store_key("user1", "anthropic", "test")
        assert self.vault.delete_vault("user1") is True
        assert self.vault.get_key("user1", "anthropic") is None

    def test_delete_vault_nonexistent(self):
        assert self.vault.delete_vault("user1") is False

    def test_empty_key_rejected(self):
        with pytest.raises(KeyVaultError, match="cannot be empty"):
            self.vault.store_key("user1", "anthropic", "")

    def test_whitespace_key_rejected(self):
        with pytest.raises(KeyVaultError, match="cannot be empty"):
            self.vault.store_key("user1", "anthropic", "   ")

    def test_key_stripped(self):
        """Keys with leading/trailing whitespace are trimmed."""
        self.vault.store_key("user1", "anthropic", "  sk-test  ")
        assert self.vault.get_key("user1", "anthropic") == "sk-test"

    def test_wrong_master_key_fails(self):
        """Cannot decrypt with a different master key."""
        self.vault.store_key("user1", "anthropic", "secret-key")
        wrong_key = generate_master_key()
        vault2 = KeyVault(vault_dir=self.tmpdir, master_key=wrong_key)
        with pytest.raises(KeyVaultError):
            vault2.get_key("user1", "anthropic")

    def test_decrypt_error_message_is_sanitized(self):
        """Decryption failures should not leak user ids or raw crypto details."""
        self.vault.store_key("user-secret", "anthropic", "secret-key")
        vault_file = self.vault._vault_path("user-secret")
        vault_file.write_bytes(b"not-a-valid-fernet-payload")

        with pytest.raises(KeyVaultError) as exc_info:
            self.vault.get_key("user-secret", "anthropic")

        message = str(exc_info.value)
        assert "user-secret" not in message
        assert "not-a-valid-fernet-payload" not in message

    def test_file_is_encrypted_on_disk(self):
        """Vault file should not contain plaintext key."""
        self.vault.store_key("user1", "anthropic", "sk-my-secret-key-12345")
        vault_file = self.vault._vault_path("user1")
        raw = vault_file.read_bytes()
        assert b"sk-my-secret-key-12345" not in raw


@needs_crypto
class TestGenerateMasterKey:
    """Test master key generation."""

    def test_generates_valid_key(self):
        key = generate_master_key()
        assert isinstance(key, str)
        assert len(key) > 20  # Fernet keys are 44 chars base64

    def test_generates_unique_keys(self):
        key1 = generate_master_key()
        key2 = generate_master_key()
        assert key1 != key2
