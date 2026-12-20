# Reslan Tinawi — personal blog

Source for [reslan-tinawi.co.uk](https://reslan-tinawi.co.uk), built with Jekyll and the Chirpy theme (pinned to 7.6.0).

## Local development

Use Ruby 3.4 or a compatible Ruby version required by Chirpy 7.6.0:

```bash
bundle install
bundle exec jekyll serve --livereload
```

## Deployment

`.github/workflows/pages-deploy.yml` builds and deploys the site with GitHub Actions. The repository's GitHub Pages source must be set to **GitHub Actions** for this workflow to publish it.
