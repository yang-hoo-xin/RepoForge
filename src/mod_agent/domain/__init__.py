"""Domain adapter and GameProfile contracts."""

from .._exports import lazy_exports as _lazy_exports

__all__, __getattr__, __dir__ = _lazy_exports(globals(), {
    "DomainAdapter": "models",
    "DomainAdapterRegistry": "models",
    "DomainPathDecision": "models",
    "DomainProfile": "models",
    "DomainReviewPolicy": "models",
    "DomainRoute": "models",
    "EvidenceQuery": "models",
    "GTFOAdapter": "gtfo",
    "GTFO_DOMAIN_NAME": "gtfo",
    "RuntimeProfile": "models",
    "UnsupportedDomainAdapter": "unsupported",
    "VerificationPlan": "models",
    "build_gtfo_profile": "gtfo",
})
