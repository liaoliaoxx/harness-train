# Open-source release checklist

- [ ] Choose and add a license for the original Harness code.
- [ ] Add the final paper title, author list, venue, and `CITATION.cff`.
- [ ] Replace placeholder model names and endpoints in the configs intended
      for reproduction.
- [ ] Confirm redistribution terms for every committed dataset split and the
      vendored Pi source snapshot.
- [ ] Revoke the credential that was hard-coded in the private working tree.
- [ ] Run `python scripts/audit_public_release.py` and all unit tests.
- [ ] Build Pi from a fresh checkout with `npm --prefix pi ci` and
      `npm --prefix pi run build`.
- [ ] Reproduce at least one smoke task for every benchmark claimed by the
      paper.

