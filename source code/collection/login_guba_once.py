import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--storage_state", default="data/interim/guba/guba_storage_state.json")
    args = ap.parse_args()

    storage_state = Path(args.storage_state)
    storage_state.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        ctx = browser.new_context()
        page = ctx.new_page()

        page.goto("https://guba.eastmoney.com/list,000001.html", wait_until="domcontentloaded")

        print("\n请在打开的浏览器里手动完成验证或登录。")
        input("完成后按回车保存会话状态...")

        ctx.storage_state(path=str(storage_state))
        print(f"已保存会话：{storage_state}")

        ctx.close()
        browser.close()


if __name__ == "__main__":
    main()
