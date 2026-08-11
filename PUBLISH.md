# Publish to GitHub

Create an empty GitHub repository, then run:

```bash
git remote add origin git@github.com:YOUR_ORG/mage-vl-gguf.git
git branch -M main
git push -u origin main
```

The model files exceed GitHub limits and must be hosted in a Hugging Face model
repository. Replace `YOUR_ORG/Mage-VL-GGUF` in the documentation after upload.

