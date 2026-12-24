{
  description = "Dynamic SDF engine (Python + ModernGL)";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      py = pkgs.python313.withPackages (ps: with ps; [
        moderngl moderngl-window glfw numpy pyglm numba pillow pytest
      ]);
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = [ py pkgs.glfw pkgs.glslang pkgs.mesa-demos ];
        LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
          pkgs.stdenv.cc.cc.lib pkgs.libGL pkgs.glfw pkgs.wayland pkgs.libxkbcommon pkgs.libx11 pkgs.zlib pkgs.libxext pkgs.libxrandr pkgs.libxi pkgs.libxcursor pkgs.libxinerama pkgs.libxrender pkgs.libxfixes
        ] + ":/run/opengl-driver/lib";
        PYGLFW_LIBRARY = "${pkgs.glfw}/lib/libglfw.so";
        shellHook = ''
          [ -d .venv ] || python -m venv --system-site-packages .venv
          source .venv/bin/activate
          python -c "import imgui_bundle, sys; sys.exit(imgui_bundle.__version__ >= \"1.92\")" 2>/dev/null || pip install -q --disable-pip-version-check "imgui-bundle<1.92" || echo "imgui-bundle install failed (optional)"
        '';
      };
    };
}
