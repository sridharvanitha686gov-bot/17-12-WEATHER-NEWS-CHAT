import sys
import unittest
from unittest.mock import patch

import app


class MainTests(unittest.TestCase):
    def run_once(self, delivery_succeeded: bool) -> int:
        config = app.Config(
            receivers=["recipient@example.com"],
            currents_api_key="test",
            sender_email="sender@example.com",
            app_password="test",
        )
        with (
            patch("app.load_env_file"),
            patch("app.Config.from_env", return_value=config),
            patch("app.setup_logger"),
            patch("app.deliver", return_value=delivery_succeeded),
            patch.object(sys, "argv", ["app.py", "--once"]),
        ):
            return app.main()

    def test_once_returns_failure_when_delivery_fails(self) -> None:
        self.assertEqual(self.run_once(False), 1)

    def test_once_returns_success_when_delivery_succeeds(self) -> None:
        self.assertEqual(self.run_once(True), 0)


if __name__ == "__main__":
    unittest.main()
