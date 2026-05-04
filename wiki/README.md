# SafeSight wiki source

These markdown files are the source for the GitHub Wiki of
`UNH-TCOE-ECECS/SafeSight`. GitHub stores wiki content in a separate git
repository at `<repo-url>.wiki.git`, so publishing means pushing this folder
into that wiki repo.

## One‑time setup — initialise the wiki

GitHub will only accept pushes to the wiki repo after the wiki has been
*initialised* once via the web UI. Go to:

```
https://github.com/UNH-TCOE-ECECS/SafeSight/wiki
```

and click **Create the first page** (any placeholder content). After saving
it once, the wiki repo is real and clonable.

## Publish these files

```bash
# from the project root
git clone https://github.com/UNH-TCOE-ECECS/SafeSight.wiki.git ../SafeSight.wiki
cp wiki/*.md ../SafeSight.wiki/
cd ../SafeSight.wiki
git add .
git commit -m "Publish full project wiki"
git push origin master            # the wiki's default branch is 'master', not 'main'
```

That's it — refresh the wiki page in the browser and every page below will be
live.

## Pages

| File | Purpose |
|---|---|
| `Home.md` | Landing page with the navigation matrix. |
| `Project-Overview.md` | What the project is and why. |
| `Architecture.md` | System diagram, module map, caching. |
| `Data-Pipeline.md` | Dataset, audio loading, feature extraction. |
| `Models.md` | Supervised + anomaly models with metrics. |
| `Web-App.md` | Sidebar, every tab, code map. |
| `Maintenance-Reports-and-Retrieval.md` | TF‑IDF retrieval design. |
| `Recommendation-System.md` | LLM + rule‑based fallback. |
| `Setup-and-Installation.md` | Install / launch / verify. |
| `Usage-Guide.md` | Step‑by‑step demo flow. |
| `Evaluation-and-Results.md` | Held‑out metrics, plots, honest limitations. |
| `Troubleshooting.md` | Concrete fixes for known failure modes. |
| `Future-Work.md` | Roadmap. |
| `_Sidebar.md` | Right‑hand navigation rendered on every wiki page. |
| `_Footer.md` | Footer rendered on every wiki page. |

## Editing tips

- GitHub Wiki transforms `Project-Overview.md` into the URL `…/wiki/Project-Overview` — keep the filenames and the in‑page links aligned.
- `_Sidebar.md` and `_Footer.md` are special filenames that GitHub renders on every page; don't rename them.
- When you change a page, just `cp` the updated file into the wiki clone and push again. The wiki repo's history is your audit log.
