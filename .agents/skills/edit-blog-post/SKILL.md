---
name: edit-blog-post
description: Edit or review Brian Keng's Bounded Rationality posts in source/posts/ or posts/ in the Nikola blog. Use for proofreading, linking cross-references, reviewing math and explanations, or suggesting citations while preserving the author's voice.
---

# Edit a Bounded Rationality post

Read the whole requested post, including notes and references. Limit post edits to the requested passages and tasks. For review-only requests, keep the post unchanged. For a full editing pass, apply the safe edits below and leave substantive changes for the author. In both cases, deliver the review in chat and in a checklist beside the post.

## Preserve the voice

Use the surrounding paragraphs as the style guide. Keep the first person, contractions, asides, jokes, informal transitions, spelling variants, sentence rhythm, and level of mathematical detail. Preserve spacing and line wrapping where practical. Avoid stylistic rewrites and unrelated formatting churn.

Fix clear typos, accidental repetitions, missing words, and unambiguous grammar mistakes directly. Repair incorrect reference numbers, citation keys, and URLs when the intended destination is clear and verified. For example, fix “trying to keeping” to “trying to keep”. A missing gradient in an explanation or a wrong subscript in a sum belongs on the review list, even when the fix looks obvious.

## Link every clear reference

Map headings, equation tags, figures, tables, appendices, citations, and notes before editing. Match by meaning as well as label. Look for repeated mentions, grouped numbers, ranges, abbreviations, and phrases like “the previous subsection”. Check captions, footnotes, and derivation annotations too. Link each explicit destination, including both ends of a range. Reuse working links and targets so a second pass adds no duplicates.

Follow the post's existing format. In Nikola reStructuredText, give the math directive a name so the link works even before MathJax loads.

```rst
.. math::
    :name: eq-a-2

    y = x^2 \tag{A.2}

Plugging `Equation A.2 <eq-a-2_>`__ into `Equation 9 <eq-9_>`__ gives us ...
From `Equations 8 <eq-8_>`__ and `9 <eq-9_>`__, ...
```

- Add a unique `:name:` to the referenced math directive, matching its indentation. Leave the formula and visible `\tag` intact. For repeated tags, use distinct descriptive targets when context identifies the right display. Flag numbering conflicts and unresolved mentions without guessing or renumbering the derivation.
- In a LaTeX annotation after `&&`, prefer the name of the identity or result used in that step. For example, write `&& \href{#eq-4}{\text{Log derivative trick}}`. Keep the link pointed at the equation itself. When no clear name exists, use a linked equation number. Preserve the math and alignment.
- Link a unique heading with `` `the previous section <Background_>`__ ``. For a complex heading or appendix, place `.. _appendix-a:` on its own line followed by a blank line before the heading, then use `` `Appendix A <appendix-a_>`__ ``. Name figures and tables similarly.
- Use `[Lambert]_` for an existing `.. [Lambert]` entry. Link mentions of that work to the entry and its title to a verified source. Keep older bulleted bibliographies and numbered notes distinct. Preserve `[#]_` footnote order.
- Use `` `my earlier post <link://slug/actual-slug>`__ `` with the destination's metadata slug. Link clearly identified external works already mentioned using a verified direct URL. Keep suggested new sources separate.

Protect Nikola metadata, teaser markers, directives, code, and raw embeds. For notebooks, edit only Markdown prose and links using the notebook's conventions. Preserve code, outputs, and metadata.

## Review the substance

Trace definitions, assumptions, derivations, and conclusions. Check whether the examples, figures, and sources support the claims. Flag conceptual mistakes, omitted reasoning or conditions, mathematical errors, and ambiguous references. Explain why each matters and propose a specific correction in the author's voice. Distinguish confirmed errors from questions that depend on intent.

Look for missing attributions or claims that would benefit from a source. Check the existing bibliography first. Verify suggestions against primary papers, books, or official sources. Give the title, author, direct link, what it supports, and the exact phrase or sentence where the citation should go. Never add a new work or apply a substantive correction without the author's approval.

## Verify and report

Review the diff for unintended changes. After editing a post, run these commands from `source/`, the directory containing `conf.py`. Substitute the post's metadata slug, which can differ from its filename.

```sh
uv run nikola build
uv run python ../.agents/skills/edit-blog-post/scripts/check_links.py "output/posts/<slug>/index.html"
```

The [checker](scripts/check_links.py) flags missing local targets, duplicate IDs, unresolved markup, and repeated equation tags. Its line numbers refer to HTML. Check the rendered destinations for meaning, verify external links separately, and search the source once more for unlinked mentions. Report unresolved issues and any checks you couldn't complete.

## Deliver the review in both places

Give the full review in chat and save the same findings in a Markdown checklist beside each post. Replace the source extension with `.review.md` (for example, `posts/rl-math.rst` gets `posts/rl-math.review.md`). Keep review notes out of the published post.

- Use **For review** and **Suggested references** in both places. Include the proposed corrections, links, and citation placements in both. Say when a section has no findings.
- Show **Before** and **After** for every proposed change. Quote the smallest relevant passage or equation exactly, then give the actual replacement in the author's voice. For an insertion, show the existing text and the same text with the addition, including the citation marker for a new reference. Explain the reason separately.
- Give each item a stable number shared across both copies and unique across the two sections. Identify the section or equation and link to the current source line. In the checklist, use checkboxes and relative links such as `- [ ] 1. [Equation 1](rl-math.rst#L57) …`.
- On later passes, update the existing checklist. Preserve the author's notes, decisions, and checked items. Reuse item numbers for recurring findings and avoid duplicates.
- In chat, also link to the checklist and briefly summarize applied edits and verification. On follow-up, apply only approved changes, recheck the result, and mark resolved items in the checklist. Keep explanations and proposals separate from approvals, including when the author approves only part of an item.
