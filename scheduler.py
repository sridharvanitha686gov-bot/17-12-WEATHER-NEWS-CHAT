import sys
import time
from datetime import datetime

from app import (
    AgentState,
    ensure_smtp_credentials,
    load_env_file,
    load_initial_receivers,
    run_report,
)


def main() -> None:
    load_env_file()
    state = AgentState(receivers=load_initial_receivers())

    if not state.receivers:
        raw = input("Enter recipient email(s), comma-separated: ").strip()
        state.receivers = [r.strip() for r in raw.split(",") if r.strip()]

    ensure_smtp_credentials(state)

    if len(sys.argv) > 1:
        target_time = sys.argv[1].strip()
    else:
        target_time = input("Enter schedule time (HH:MM, 24h): ").strip()

    datetime.strptime(target_time, "%H:%M")
    print(f"Current time : {datetime.now().strftime('%H:%M:%S')}")
    print(f"Waiting for  : {target_time} (Ctrl+C to cancel)...")

    while True:
        now = datetime.now()
        if now.strftime("%H:%M") == target_time:
            msg = run_report(state, send_email=True)
            print(f"[{now.strftime('%H:%M:%S')}] {msg}")
            print("Done. Exiting scheduler.")
            break
        time.sleep(1)


if __name__ == "__main__":
    main()
