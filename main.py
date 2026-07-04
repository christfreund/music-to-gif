from album_to_gif_image_bind import run_pipeline


def main():
    run_pipeline(
        base_radius=2.5,
        weight_embeddings=0,
        random_seed=42,
        n_frames=16,
        decoder_steps=12,
        embeddings_center=["cover"],
        embeddings_dir1=["audio"],
        embeddings_dir2=["lyrics", "annotations"]
    )


if __name__ == "__main__":
    main()