import json
import os

class JutsuEngine:

    def __init__(self):

        with open(
            "app/data/jutsus.json",
            "r"
        ) as f:

            self.jutsus = json.load(f)

        self.buffer = []

    def add_sign(self, sign):

        self.buffer.append(sign)

        print("BUFFER:", self.buffer)

        if len(self.buffer) > 20:
            self.buffer.pop(0)

        return self.detect()

    def detect(self):

        print("BUFFER:", self.buffer)

        for jutsu in self.jutsus:

            seq = jutsu["sequence"]

            print(
                "Checking:",
                seq,
                "against",
                self.buffer[-len(seq):]
            )

            if self.buffer[-len(seq):] == seq:

                print("MATCHED:", jutsu["name"])

                return {
                    "detected": True,
                    "jutsu": jutsu
                }

        return {
            "detected": False
        }