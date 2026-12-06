"""Web interface for `aihf web`: a page and a JSON API over hedge_fund.analyze."""

from hedge_fund.web.app import create_app

__all__ = ["create_app"]
