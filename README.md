# photo-restorer

Restoration pipeline for digitized slides and photos, written in Rust: removes dust and scratches,
trims scan borders, reduces grain and corrects faded colors.

The code is being added in small reviewed pull requests. The application works; the guide follows.
To try it (Windows or Linux, NVIDIA graphics card recommended) with [mise](https://mise.jdx.dev):

```text
mise trust && mise install
mise run setup                                 # builds phr, downloads the rest; needs 8 GB
target/release/phr init --input <your slides>  # writes config.toml; the slides are only ever read
mise run sample 20                             # restores 20 of them: see output/ and review/
```

`mise run dist` puts the application and its models into `dist/photo-restorer`, to copy to a PC
without these tools. `START.txt` in there tells how to go on.

## License

[MIT + No Capture (MITNC-1.1)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE), see
[LICENSE](LICENSE): MIT-style rights, commercial use included, for everyone except AI companies that
restrict research or access in the ways the license describes. This makes the project
source-available, not open source as the OSI defines it. Models and GPU libraries used by the
application are not part of this repository and keep their own licenses, see
[licenses/](licenses/README.md).
