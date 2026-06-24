import { useEffect, useRef } from "react";

function EffectCanvas({
  effect,
  handPos,
  cloneImage
}) {

  const canvasRef = useRef(null);
  const handPosRef = useRef(handPos);

  const cloneRef =
    useRef(new Image());

  useEffect(() => {

    handPosRef.current =
      handPos;

  }, [handPos]);

  useEffect(() => {

    if (cloneImage) {

      cloneRef.current.src =
        cloneImage;

    }

  }, [cloneImage]);

  useEffect(() => {

    const canvas =
      canvasRef.current;

    if (!canvas) return;

    canvas.width = 1280;
    canvas.height = 720;

    const ctx =
      canvas.getContext("2d");

    const rasengan =
      new Image();

    const chidori =
      new Image();

    const fireball =
      new Image();

    rasengan.src =
      "/effects/rasengan.jpg";

    chidori.src =
      "/effects/chidori.jpg";

    fireball.src =
      "/effects/fireball.jpg";

    let angle = 0;
    let animationFrame;

    function draw() {

      ctx.clearRect(
        0,
        0,
        canvas.width,
        canvas.height
      );

      angle += 0.05;

      const currentPos =
        handPosRef.current;

      const x =
        currentPos.x *
        canvas.width;

      const y =
        currentPos.y *
        canvas.height;

      // ===================
      // RASENGAN
      // ===================

      if (
        effect === "rasengan"
      ) {

        ctx.save();

        ctx.translate(
          x,
          y
        );

        ctx.rotate(angle);

        ctx.drawImage(
          rasengan,
          -80,
          -80,
          160,
          160
        );

        ctx.restore();
      }

      // ===================
      // CHIDORI
      // ===================

      if (
        effect === "chidori"
      ) {

        ctx.save();

        ctx.translate(
          x,
          y
        );

        ctx.rotate(
          -angle * 2
        );

        ctx.drawImage(
          chidori,
          -90,
          -90,
          180,
          180
        );

        ctx.restore();
      }

      // ===================
      // FIREBALL
      // ===================

      if (
        effect === "fireball"
      ) {

        ctx.save();

        ctx.translate(
          x,
          y
        );

        ctx.drawImage(
          fireball,
          -150,
          -100,
          300,
          200
        );

        ctx.restore();
      }

      // ===================
      // SHADOW CLONE
      // ===================

      if (
        effect === "shadowclone" &&
        cloneImage
      ) {

        const clone =
          cloneRef.current;

        ctx.globalAlpha = 0.8;

        const clones = [
          [100, 150],
          [350, 250],
          [900, 150],
          [700, 320],
          [500, 80]
        ];

        clones.forEach(
          ([cx, cy]) => {

            ctx.drawImage(
              clone,
              cx,
              cy,
              300,
              400
            );

          }
        );

        ctx.globalAlpha = 1;
      }

      animationFrame =
        requestAnimationFrame(
          draw
        );
    }

    draw();

    return () => {

      cancelAnimationFrame(
        animationFrame
      );

    };

  }, [
    effect,
    cloneImage
  ]);

  return (
    <canvas
      ref={canvasRef}
      style={{
        position: "absolute",
        top: 0,
        left: 0,
        width: "1280px",
        height: "720px",
        pointerEvents: "none",
        zIndex: 100
      }}
    />
  );
}

export default EffectCanvas;