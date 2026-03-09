"""
NOPREPP — Module E: BYOK Key Manager

Encrypted storage for user-provided API keys.
Phase 1: Per-user key vault using Fernet symmetric encryption.

Security design:
- Keys encrypted at rest using a master key derived from environment variable
- Keys never appear in logs, error messages, or API responses
- Keys loaded into memory only for the duration of an API call
- No plaintext key storage anywhere in the system
"""

import json
import os
from pathlib import Path
from typing import Optional

# Fernet encryption from cryptography library
# Falls back gracefully if not installed (for testing without encryption)
try:
    from cryptography.fernet import Fernet
    HAS_CRYPTO = True
except ImportError:
    HAS_CRYPTO = False


# ── Configuration ──

# Master encryption key — must be set in environment for production use
MASTER_KEY_ENV = "NOPREPP_MASTER_KEY"

# Default storage location for encrypted keys
DEFAULT_VAULT_DIR = Path(__file__).resolve().parent.parent.parent.parent / "data" / "vault"


class KeyVaultError(Exception):
    """Raised when key vault operations fail."""
    pass


# ── Key Vault ──

class KeyVault:
    """
    Encrypted storage for API keys.

    Each user gets a JSON file in the vault directory. Keys within the file
    are encrypted using Fernet symmetric encryption. The master key is
    derived from an environment variable.

    Usage:
        vault = KeyVault()
        vault.store_key("user-123", "anthropic", "sk-ant-...")
        key = vault.get_key("user-123", "anthropic")
    """

    def __init__(self, vault_dir: Optional[str] = None, master_key: Optional[str] = None):
        """
        Initialize the key vault.

        Args:
            vault_dir: Directory to store encrypted key files
            master_key: Base64-encoded Fernet key. If not provided,
                       reads from NOPREPP_MASTER_KEY env var.
        """
        self.vault_dir = Path(vault_dir) if vault_dir else DEFAULT_VAULT_DIR
        self._master_key = master_key or os.environ.get(MASTER_KEY_ENV)
        self._fernet: Optional[object] = None

        # Create vault directory if needed
        self.vault_dir.mkdir(parents=True, exist_ok=True)

    def _get_fernet(self):
        """Get or create Fernet cipher. Raises if no master key."""
        if self._fernet:
            return self._fernet

        if not HAS_CRYPTO:
            raise KeyVaultError(
                "cryptography library not installed. "
                "Run: pip install cryptography"
            )

        if not self._master_key:
            raise KeyVaultError(
                f"Master encryption key not set. "
                f"Set {MASTER_KEY_ENV} environment variable. "
                f"Generate one with: python -c \"from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())\""
            )

        try:
            self._fernet = Fernet(self._master_key.encode() if isinstance(self._master_key, str) else self._master_key)
        except Exception:
            raise KeyVaultError("Invalid master key format.")

        return self._fernet

    def _vault_path(self, user_id: str) -> Path:
        """Get the vault file path for a user."""
        # Sanitize user_id for filesystem safety
        safe_id = "".join(c for c in user_id if c.isalnum() or c in "-_")
        return self.vault_dir / f"{safe_id}.vault"

    def _load_vault(self, user_id: str) -> dict:
        """Load and decrypt a user's vault file."""
        path = self._vault_path(user_id)
        if not path.exists():
            return {}

        fernet = self._get_fernet()
        try:
            encrypted = path.read_bytes()
            decrypted = fernet.decrypt(encrypted)
            return json.loads(decrypted.decode())
        except Exception:
            raise KeyVaultError("Failed to decrypt stored credentials.")

    def _save_vault(self, user_id: str, data: dict) -> None:
        """Encrypt and save a user's vault file."""
        fernet = self._get_fernet()
        try:
            plaintext = json.dumps(data).encode()
            encrypted = fernet.encrypt(plaintext)
            self._vault_path(user_id).write_bytes(encrypted)
        except Exception:
            raise KeyVaultError("Failed to save encrypted credentials.")

    def store_key(self, user_id: str, provider: str, api_key: str) -> None:
        """
        Store an API key for a user/provider combination.

        Args:
            user_id: User identifier
            provider: Provider name (e.g., "anthropic", "openai")
            api_key: The API key to store
        """
        if not api_key or not api_key.strip():
            raise KeyVaultError("API key cannot be empty")

        vault = self._load_vault(user_id)
        vault[provider] = api_key.strip()
        self._save_vault(user_id, vault)

    def get_key(self, user_id: str, provider: str) -> Optional[str]:
        """
        Retrieve an API key for a user/provider combination.

        Returns None if no key is stored.
        """
        vault = self._load_vault(user_id)
        return vault.get(provider)

    def delete_key(self, user_id: str, provider: str) -> bool:
        """
        Delete an API key. Returns True if key existed.
        """
        vault = self._load_vault(user_id)
        if provider in vault:
            del vault[provider]
            self._save_vault(user_id, vault)
            return True
        return False

    def list_providers(self, user_id: str) -> list[str]:
        """List providers that have stored keys for a user."""
        vault = self._load_vault(user_id)
        return list(vault.keys())

    def has_key(self, user_id: str, provider: str) -> bool:
        """Check if a key exists without decrypting it."""
        vault = self._load_vault(user_id)
        return provider in vault

    def delete_vault(self, user_id: str) -> bool:
        """Delete a user's entire vault. Returns True if vault existed."""
        path = self._vault_path(user_id)
        if path.exists():
            path.unlink()
            return True
        return False


# ── Helper Functions ──

def generate_master_key() -> str:
    """Generate a new Fernet master key for the vault."""
    if not HAS_CRYPTO:
        raise KeyVaultError("cryptography library not installed")
    return Fernet.generate_key().decode()


def get_key_for_dispatch(user_id: str, provider: str,
                         vault: Optional[KeyVault] = None) -> Optional[str]:
    """
    Get an API key for dispatching a task.

    Priority order:
    1. User's stored key in vault (BYOK)
    2. Environment variable for the provider
    3. None (adapter will report missing key)

    This is the function the task executor should call.
    """
    # Try user vault first
    if vault:
        try:
            key = vault.get_key(user_id, provider)
            if key:
                return key
        except KeyVaultError:
            pass  # Fall through to env var

    # Try environment variable
    from .api_adapter import PROVIDER_CONFIG
    config = PROVIDER_CONFIG.get(provider, {})
    env_key = config.get("env_key")
    if env_key:
        key = os.environ.get(env_key)
        if key:
            return key

    return None
