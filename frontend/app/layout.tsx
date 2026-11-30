import "./globals.css";
import type { Metadata } from "next";
export const metadata:Metadata={title:"UNMASKED — Evidence desk",description:"A careful first look at a suspicious video clip."};
export default function RootLayout({children}:{children:React.ReactNode}){return <html lang="en"><body>{children}</body></html>}
