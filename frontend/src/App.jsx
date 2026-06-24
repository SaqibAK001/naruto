import Webcam from "react-webcam";
import { useRef, useEffect, useState } from "react";
import EffectCanvas from "./components/EffectCanvas";
import { initSegmentation } from "./utils/removeBackground";

function App() {

  const webcamRef = useRef(null);
  const effectTimerRef = useRef(null);

  const [sign, setSign] = useState("No Hand");
  const [jutsu, setJutsu] = useState("Waiting...");
  const [loading, setLoading] = useState(false);

  const [effect, setEffect] = useState(null);

  const [handPos, setHandPos] = useState({
    x: 0.5,
    y: 0.5
  });

  const [cloneImage, setCloneImage] =
    useState(null);

  async function createCloneImage() {

    if (!webcamRef.current)
      return null;

    const video =
      webcamRef.current.video;

    const segmenter =
      await initSegmentation();

    return new Promise(
      async (resolve) => {

        segmenter.onResults(
          (results) => {

            const canvas =
              document.createElement(
                "canvas"
              );

            canvas.width =
              video.videoWidth;

            canvas.height =
              video.videoHeight;

            const ctx =
              canvas.getContext("2d");

            ctx.drawImage(
              results.segmentationMask,
              0,
              0,
              canvas.width,
              canvas.height
            );

            ctx.globalCompositeOperation =
              "source-in";

            ctx.drawImage(
              video,
              0,
              0,
              canvas.width,
              canvas.height
            );

            resolve(
              canvas.toDataURL(
                "image/png"
              )
            );
          }
        );

        await segmenter.send({
          image: video
        });

      }
    );
  }

  useEffect(() => {

    const interval = setInterval(
      async () => {

        if (loading) return;

        if (!webcamRef.current)
          return;

        const imageSrc =
          webcamRef.current
            .getScreenshot();

        if (!imageSrc) return;

        setLoading(true);

        try {

          const blob =
            await fetch(imageSrc)
              .then(r => r.blob());

          const formData =
            new FormData();

          formData.append(
            "file",
            blob,
            "frame.jpg"
          );

          const classifyResponse =
            await fetch(
              "http://127.0.0.1:8003/classify",
              {
                method: "POST",
                body: formData
              }
            );

          const classifyData =
            await classifyResponse.json();

          if (
            !classifyData.sign
          ) {

            setSign("No Hand");
            return;

          }

          setSign(
            classifyData.sign
          );

          setHandPos({
            x:
              classifyData.hand_x,
            y:
              classifyData.hand_y
          });

          const jutsuResponse =
            await fetch(
              "http://127.0.0.1:8004/sign",
              {
                method: "POST",
                headers: {
                  "Content-Type":
                    "application/json"
                },
                body:
                  JSON.stringify({
                    sign:
                      classifyData.sign
                  })
              }
            );

          const jutsuData =
            await jutsuResponse.json();

          if (
            jutsuData.detected
          ) {

            const jutsuName =
              jutsuData.jutsu.name;

            setJutsu(
              jutsuName
            );

            const lower =
              jutsuName.toLowerCase();

            if (
              lower.includes(
                "rasengan"
              )
            ) {

              setEffect(
                "rasengan"
              );

            }

            else if (
              lower.includes(
                "chidori"
              )
            ) {

              setEffect(
                "chidori"
              );

            }

            else if (
              lower.includes(
                "fire"
              )
            ) {

              setEffect(
                "fireball"
              );

            }

            else if (
              lower.includes(
                "shadow"
              )
            ) {

              setEffect(
                "shadowclone"
              );

              const clone =
                await createCloneImage();

              setCloneImage(
                clone
              );

            }

            clearTimeout(
              effectTimerRef.current
            );

            effectTimerRef.current =
              setTimeout(() => {

                setEffect(null);

              }, 3000);

          }

        }
        catch (err) {

          console.error(
            "ERROR:",
            err
          );

        }
        finally {

          setLoading(false);

        }

      },
      50
    );

    return () => {

      clearInterval(interval);

      clearTimeout(
        effectTimerRef.current
      );

    };

  }, [loading]);

  return (

    <div
      style={{
        textAlign: "center",
        padding: "20px"
      }}
    >

      <h1>
        Naruto Jutsu Trainer
      </h1>

      <div
        style={{
          position: "relative",
          display: "inline-block"
        }}
      >

        <Webcam
          ref={webcamRef}
          mirrored={true}
          screenshotFormat="image/jpeg"
          screenshotQuality={1}
          audio={false}
          width={1280}
          height={720}
          videoConstraints={{
            width: 1280,
            height: 720,
            facingMode: "user"
          }}
        />

        <EffectCanvas
          effect={effect}
          handPos={handPos}
          cloneImage={cloneImage}
        />

      </div>

      <h2>
        Current Sign: {sign}
      </h2>

      <h2>
        Jutsu: {jutsu}
      </h2>

    </div>

  );

}

export default App;