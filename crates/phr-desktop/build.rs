fn main() {
    // the program can also be compiled and checked before the pages are built
    std::fs::create_dir_all("../../ui/dist/ui/browser").expect("the folder of the pages");
    tauri_build::build()
}
